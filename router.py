import asyncio
import argparse
import contextlib
import datetime as dt
import hmac
import json
import re
import sys
import time
from dataclasses import dataclass, field

from aiohttp import ClientSession, ClientTimeout, ClientError, web
from yarl import URL

from deploy import LOCAL, ROOT, settings, environment
from anthropic_bridge import to_openai, from_openai, stream_from_openai, estimate_tokens, event

MODEL = "qwen38-27b-q8"
PATHS = ("/v1/messages", "/v1/messages/count_tokens", "/v1/chat/completions")
CREDIT = re.compile(r"credit.{0,45}(exhaust|deplet|limit|insufficient|too low|ran out)|"
                    r"(insufficient|out of|no remaining|exhausted).{0,20}credit|"
                    r"billing (issue|limit|disabled|error)|spend(ing)? limit|payment required", re.I)


def month():
    return dt.datetime.now(dt.UTC).strftime("%Y-%m")


@dataclass
class Backend:
    name: str
    url: str
    headers: dict = field(repr=False)
    exhausted: str = ""
    until: float = 0
    ready: float = 0
    reason: str = ""
    usage: float | None = None
    usage_month: str = ""
    billing: str = "unknown"
    lock: asyncio.Lock = field(default_factory=asyncio.Lock)
    kind: str = "llama"
    waking_since: float = 0
    wake_error: str = ""
    last_contact: float = 0
    active_requests: int = 0
    wake_task: asyncio.Task | None = field(default=None, repr=False)
    app_name: str = ""
    stopping: bool = False

    def state(self):
        if self.exhausted == month():
            return "exhausted"
        if self.until > time.time():
            return "cooldown"
        return "ready" if self.ready > time.time() else "unprobed"

    def fail(self, reason, seconds, exhausted=False):
        self.reason = reason
        self.ready = 0
        if exhausted:
            self.exhausted = month()
        else:
            self.until = time.time() + seconds


def error(request, status, message):
    kind = "authentication_error" if status == 401 else "invalid_request_error" if status < 500 else "overloaded_error"
    data = {"error": {"type": kind, "message": message}}
    if request.path.startswith("/v1/messages"):
        data["type"] = "error"
    return web.json_response(data, status=status)


class Router:
    def __init__(self, config, local):
        self.cfg = config
        self.key = local["key"].encode()
        if not self.key:
            raise ValueError("Missing local key")
        self.pool = []
        for name in config["profiles"]:
            b = local["backends"][name]
            kind = b.get("backend", "llama")
            if kind not in ("llama", "vllm"):
                raise ValueError("Unknown backend type")
            app_name = b.get("app") or config.get("app_name") or ("qwen38-27b-q8-vllm" if kind == "vllm" else "qwen38-27b-q8")
            self.pool.append(Backend(name, b["url"], {"Modal-Key": b["id"], "Modal-Secret": b["secret"]}, kind=kind, app_name=app_name))
        self.active = 0

    async def lifespan(self, app):
        timeout = ClientTimeout(total=None, sock_connect=20, sock_read=1000)
        async with ClientSession(timeout=timeout) as self.client:
            task = asyncio.create_task(self.poll())
            try:
                yield
            finally:
                for b in self.pool:
                    if b.wake_task and not b.wake_task.done():
                        b.wake_task.cancel()
                        with contextlib.suppress(asyncio.CancelledError):
                            await b.wake_task
                task.cancel()
                with contextlib.suppress(asyncio.CancelledError):
                    await task

    def warm_seconds(self):
        return max(10, int(self.cfg.get("warm_seconds", 120)))

    def health_payload(self):
        now = time.time()
        workspaces = {}
        for b in self.pool:
            state = b.state()
            workspaces[b.name] = dict(
                state=state,
                kind=b.kind,
                app_name=b.app_name,
                warm=(state == "ready"),
                waking=bool(b.waking_since and state == "unprobed"),
                waking_seconds=max(0, round(now - b.waking_since)) if (b.waking_since and state == "unprobed") else 0,
                wake_error=b.wake_error,
                stopping=b.stopping,
                ready_remaining_seconds=max(0, round(b.ready - now)) if state == "ready" else 0,
                last_contact_seconds=max(0, round(now - b.last_contact)) if b.last_contact else None,
                last_contact_at=round(b.last_contact * 1000) if b.last_contact else None,
                active_requests=b.active_requests,
                last_error=b.reason,
                billing=b.billing,
                usage_usd=b.usage,
                usage_month=b.usage_month,
                retry_seconds=max(0, round(b.until - now)),
            )
        return {
            "preferred": self.pool[self.active].name,
            "model": MODEL,
            "warm_seconds": self.warm_seconds(),
            "workspaces": workspaces,
        }

    async def _wake_backend(self, b):
        try:
            ok = await self.check(b)
            if not ok and not b.wake_error:
                b.wake_error = b.reason or "wake_failed"
        except asyncio.CancelledError:
            raise
        except (ClientError, TimeoutError) as exc:
            b.fail(type(exc).__name__, self.cfg["cooldown_seconds"])
            b.wake_error = b.reason
        except Exception as exc:
            b.wake_error = f"{type(exc).__name__}: {exc}"
        finally:
            if b.wake_task is asyncio.current_task():
                b.wake_task = None

    async def _target_backend(self, request):
        """Select backend from optional JSON profile field, falling back to active backend."""
        target = self.pool[self.active]
        with contextlib.suppress(ValueError, ClientError):
            body = await request.json()
            if isinstance(body, dict) and isinstance(body.get("profile"), str):
                for candidate in self.pool:
                    if candidate.name == body["profile"]:
                        return candidate
        return target

    async def _run_stop_containers(self, b):
        """Run deploy.py stop for a backend workspace in an isolated subprocess."""
        proc = await asyncio.create_subprocess_exec(
            sys.executable, str(ROOT / "deploy.py"), "stop", b.app_name,
            env=environment(b.name),
            stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE)
        try:
            stdout, stderr = await asyncio.wait_for(proc.communicate(), 45)
        finally:
            if proc.returncode is None:
                proc.kill()
                await proc.wait()
        out_text = (stdout or b"").decode(errors="replace").strip()
        err_text = (stderr or b"").decode(errors="replace").strip()
        data = None
        if proc.returncode == 0:
            with contextlib.suppress(ValueError):
                parsed = json.loads(out_text)
                if isinstance(parsed, dict):
                    data = parsed
        if data is None:
            err_msg = err_text or out_text
            return {"app": b.app_name, "stopped": [], "remaining": None, "errors": [err_msg or f"stop exit {proc.returncode}"]}
        return data

    async def stop_backend(self, b):
        """Cancel active wake probe, clear warm state, and stop Modal GPU containers."""
        b.stopping = True
        try:
            task = b.wake_task
            if task and not task.done():
                task.cancel()
                with contextlib.suppress(asyncio.CancelledError):
                    await task
            b.waking_since = 0
            b.ready = 0
            b.reason = ""
            b.wake_error = ""
            b.until = 0
            try:
                result = await self._run_stop_containers(b)
            except (TimeoutError, asyncio.TimeoutError):
                result = {"app": b.app_name, "stopped": [], "remaining": None, "errors": ["stop timed out"]}
            except Exception as exc:
                result = {"app": b.app_name, "stopped": [], "remaining": None, "errors": [f"{type(exc).__name__}: {exc}"]}
        finally:
            b.stopping = False
        if result.get("errors"):
            b.wake_error = "; ".join(str(x) for x in result["errors"])[:200]
        return {**self.health_payload(), "stop": result}

    async def costs(self, b):
        proc = await asyncio.create_subprocess_exec(
            sys.executable, str(ROOT / "deploy.py"), "usage", env=environment(b.name),
            stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.DEVNULL)
        try:
            stdout, _ = await asyncio.wait_for(proc.communicate(), 60)
            if proc.returncode:
                raise ValueError("billing unavailable")
            report = json.loads(stdout)
            b.usage, b.usage_month = report["usd"], report["month"]
            b.billing = "ok"
            if b.usage_month == month() and b.usage >= self.cfg["monthly_usage_limit_usd"]:
                b.fail("usage threshold", 0, True)
        finally:
            if proc.returncode is None:
                proc.kill()
                await proc.wait()

    async def poll(self):
        while self.cfg.get("monthly_usage_limit_usd"):
            results = await asyncio.gather(*(self.costs(b) for b in self.pool), return_exceptions=True)
            for b, result in zip(self.pool, results):
                if isinstance(result, Exception):
                    b.billing = "unavailable"
            await asyncio.sleep(self.cfg["billing_interval_seconds"])

    async def upstream(self, b, path, payload=None):
        url = URL(b.url + path)
        for _ in range(24):
            resp = await self.client.request("GET" if payload is None else "POST", url,
                                             headers=b.headers, json=payload, allow_redirects=False)
            if resp.status != 303:
                return resp
            resp.close()
            location = resp.headers.get("Location")
            if not location:
                raise ClientError("Missing result URL")
            dest = url.join(URL(location))
            if dest.origin() != url.origin():
                raise ClientError("Invalid result redirect")
            url, payload = dest, None
        raise ClientError("Too many redirects")

    async def check(self, b):
        async with b.lock:
            if b.state() != "unprobed":
                b.waking_since = 0
                return b.state() == "ready"
            if not b.waking_since:
                b.waking_since = time.time()
            b.wake_error = ""
            try:
                async with asyncio.timeout(960):
                    for attempt in range(90):
                        async with await self.upstream(b, "/health") as resp:
                            if resp.status == 200 and b.kind == "vllm":
                                now = time.time()
                                b.ready = now + self.warm_seconds()
                                b.last_contact = now
                                b.reason = ""
                                b.wake_error = ""
                                return True
                            if resp.status == 200 and resp.content_type == "application/json":
                                if (await resp.json()).get("status") == "ok":
                                    now = time.time()
                                    b.ready = now + self.warm_seconds()
                                    b.last_contact = now
                                    b.reason = ""
                                    b.wake_error = ""
                                    return True
                            body = await resp.read()
                            if resp.status == 503 and b"loading" in body.lower() and attempt < 89:
                                await asyncio.sleep(2)
                                continue
                            self.reject(b, resp.status, body)
                            b.wake_error = b.reason
                            return False
            finally:
                b.waking_since = 0

    def reject(self, b, status, body):
        spent = status == 402 or bool(CREDIT.search(body.decode(errors="replace")))
        b.fail("credit" if spent else f"HTTP {status}", self.cfg["cooldown_seconds"], spent)

    async def handle(self, request):
        auth = request.headers.get("Authorization", "")
        key = auth[7:] if auth.startswith("Bearer ") else request.headers.get("x-api-key", "")
        if not hmac.compare_digest(key.encode(), self.key):
            return error(request, 401, "Invalid router key")
        if request.path == "/v1/models":
            return web.json_response({"object": "list", "data": [
                {"id": MODEL, "object": "model", "created": 0, "owned_by": "local"}]})
        if request.path == "/reset":
            for b in self.pool:
                if b.wake_task and not b.wake_task.done():
                    b.wake_task.cancel()
                b.exhausted = b.reason = b.wake_error = ""
                b.until = b.ready = b.waking_since = 0
            self.active = 0
        if request.path == "/wake":
            target = await self._target_backend(request)
            if not target.stopping and target.state() == "unprobed" and (not target.wake_task or target.wake_task.done()):
                target.wake_error = ""
                target.waking_since = time.time()
                target.wake_task = asyncio.create_task(self._wake_backend(target))
            return web.json_response(self.health_payload())
        if request.path == "/stop":
            target = await self._target_backend(request)
            payload = await self.stop_backend(target)
            return web.json_response(payload)
        if request.path in ("/health", "/reset"):
            return web.json_response(self.health_payload())
        try:
            data = await request.json()
        except (ValueError, ClientError):
            return error(request, 400, "Expected JSON")
        if not isinstance(data, dict) or not isinstance(data.get("messages"), list):
            return error(request, 400, "Expected messages array")
        data["model"] = MODEL
        start = self.active
        for step in range(len(self.pool)):
            index = (start + step) % len(self.pool)
            b = self.pool[index]
            committed = False
            translated = b.kind == "vllm" and request.path.startswith("/v1/messages")
            payload, path = data, request.path
            if translated:
                try:
                    payload = to_openai(data)
                except (ValueError, KeyError, TypeError, AttributeError) as exc:
                    return error(request, 400, str(exc))
                if request.path.endswith("/count_tokens"):
                    return web.json_response({"input_tokens": estimate_tokens(data)},
                                             headers={"X-Token-Count-Method": "utf8-bytes-div-3-estimate"})
                path = "/v1/chat/completions"
            b.active_requests += 1
            try:
                if not await self.check(b):
                    continue
                async with await self.upstream(b, path, payload) as resp:
                    if resp.status != 200:
                        body = await resp.read()
                        if (resp.status in (401, 402, 403, 404, 408, 429)
                                or not 400 <= resp.status < 500
                                or CREDIT.search(body.decode(errors="replace"))):
                            self.reject(b, resp.status, body)
                            continue
                        b.last_contact = time.time()
                        if translated:
                            return error(request, resp.status, body.decode(errors="replace"))
                        return web.Response(status=resp.status, body=body, content_type=resp.content_type)
                    if resp.content_type == "text/event-stream":
                        if translated:
                            stream = stream_from_openai(resp.content, MODEL, estimate_tokens(data))
                            first = await anext(stream)
                            downstream = web.StreamResponse(headers={"Content-Type": "text/event-stream",
                                                                      "Cache-Control": "no-cache"})
                            self.active = index
                            now = time.time()
                            b.ready = now + self.warm_seconds()
                            b.last_contact = now
                            committed = True
                            await downstream.prepare(request)
                            await downstream.write(first)
                            async for chunk in stream:
                                await downstream.write(chunk)
                            now = time.time()
                            b.ready = now + self.warm_seconds()
                            b.last_contact = now
                            return downstream
                        first = await resp.content.readany()
                        if not first:
                            raise ClientError("Empty stream")
                        self.active = index
                        now = time.time()
                        b.ready = now + self.warm_seconds()
                        b.last_contact = now
                        downstream = web.StreamResponse(headers={"Content-Type": "text/event-stream",
                                                                  "Cache-Control": "no-cache"})
                        committed = True
                        await downstream.prepare(request)
                        await downstream.write(first)
                        async for chunk in resp.content.iter_any():
                            await downstream.write(chunk)
                        now = time.time()
                        b.ready = now + self.warm_seconds()
                        b.last_contact = now
                        return downstream
                    body = await resp.read()
                    if resp.content_type != "application/json":
                        self.reject(b, resp.status, body)
                        continue
                    result = json.loads(body)
                    if isinstance(result, dict) and result.get("error"):
                        self.reject(b, resp.status, body)
                        continue
                    self.active = index
                    now = time.time()
                    b.ready = now + self.warm_seconds()
                    b.last_contact = now
                    if translated:
                        return web.json_response(from_openai(result, MODEL))
                    return web.Response(body=body, content_type="application/json")
            except (ClientError, TimeoutError, ValueError, KeyError, StopAsyncIteration) as exc:
                b.fail(type(exc).__name__, self.cfg["cooldown_seconds"])
                b.wake_error = b.reason
                if committed:
                    if translated:
                        await downstream.write(event("error", error={"type": "api_error",
                            "message": "Upstream stream interrupted; retry the request."}))
                        return downstream
                    raise
            finally:
                b.active_requests = max(0, b.active_requests - 1)
        return error(request, 503, "All workspaces exhausted or unavailable. Check /health and POST /reset after recovery.")

    def app(self):
        app = web.Application(client_max_size=32 * 1024 * 1024)
        app.cleanup_ctx.append(self.lifespan)
        for path in (*PATHS, "/reset", "/wake", "/stop"):
            app.router.add_post(path, self.handle)
        for path in ("/health", "/v1/models"):
            app.router.add_get(path, self.handle)
        return app


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str)
    parser.add_argument("--local", type=str)
    parser.add_argument("--host", type=str, default="127.0.0.1")
    args = parser.parse_args()
    cfg = json.loads((ROOT / args.config).read_text()) if args.config else settings()
    local_path = ROOT / args.local if args.local else LOCAL
    router = Router(cfg, json.loads(local_path.read_text()))
    web.run_app(router.app(), host=args.host, port=cfg["port"], handler_cancellation=True)
