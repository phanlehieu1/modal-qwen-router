import asyncio
import unittest
from unittest.mock import patch, AsyncMock
from aiohttp import web
from aiohttp.test_utils import TestClient, TestServer
from router import Router, MODEL, month
from deploy import PROFILES

AUTH = {"x-api-key": "test"}
CHAT = "/v1/chat/completions"
MSG = "/v1/messages"
DATA = {"model": "claude-sonnet-4", "messages": [{"role": "user", "content": "x"}]}


class TestRouter(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.calls = []
        self.errors = {}
        self.stream = b""
        self.health = []
        self.redirect = False
        self.loading = False
        local = {"key": "test", "backends": {}}
        for name in PROFILES:
            async def backend(req, name=name):
                if req.headers.get("Modal-Key") != name or req.headers.get("Modal-Secret") != "secret":
                    return web.Response(status=401)
                if req.path == "/health":
                    self.health.append(name)
                    if self.loading:
                        self.loading = False
                        return web.Response(status=503, text="Loading model")
                    return web.json_response({"status": "ok"})
                if self.redirect and not req.query:
                    raise web.HTTPSeeOther(location=req.path + "?result=1")
                if req.query:
                    return web.json_response({"method": req.method})
                body = await req.json()
                self.calls.append((name, req.path, body))
                if name in self.errors:
                    status, text = self.errors[name]
                    return web.Response(status=status, text=text)
                if self.stream:
                    resp = web.StreamResponse(headers={"Content-Type": "text/event-stream"})
                    await resp.prepare(req)
                    await resp.write(self.stream[:7])
                    await asyncio.sleep(0.01)
                    await resp.write(self.stream[7:])
                    return resp
                return web.json_response({"backend": name})

            app = web.Application()
            app.router.add_route("*", "/{tail:.*}", backend)
            server = TestServer(app)
            await server.start_server()
            self.addAsyncCleanup(server.close)
            local["backends"][name] = dict(url=str(server.make_url("/")).rstrip("/"), id=name, secret="secret")
        self.router = Router(dict(profiles=PROFILES, cooldown_seconds=60), local)
        self.client = TestClient(TestServer(self.router.app()))
        await self.client.start_server()
        self.addAsyncCleanup(self.client.close)

    async def post(self, path=CHAT, **extra):
        return await self.client.post(path, json={**DATA, **extra}, headers=AUTH)

    async def test_auth_and_passive_health(self):
        self.assertEqual((await self.client.get("/health")).status, 401)
        resp = await self.client.get("/health", headers=AUTH)
        self.assertNotIn("secret", await resp.text())
        self.assertFalse(self.health)
        resp = await self.client.get("/v1/models", headers={"Authorization": "Bearer test"})
        self.assertEqual((await resp.json())["data"][0]["id"], MODEL)

    async def test_credit_sticky_and_rollover(self):
        self.errors = {"workspace-1": (402, ""), "workspace-2": (403, "Insufficient credits"),
                       "workspace-3": (429, "busy")}
        for _ in range(2):
            self.assertEqual((await (await self.post()).json())["backend"], "workspace-4")
        self.assertEqual([c[0] for c in self.calls], [*PROFILES, "workspace-4"])
        self.assertEqual([b.state() for b in self.router.pool], ["exhausted"]*2 + ["cooldown", "ready"])
        self.router.pool[0].exhausted = "2000-01"
        self.assertEqual(self.router.pool[0].state(), "unprobed")

    async def test_exhaustion_reset(self):
        self.errors = {n: (503, "credit exhausted") for n in PROFILES}
        resp = await self.post(MSG)
        self.assertEqual(resp.status, 503)
        self.assertEqual((await resp.json())["type"], "error")
        self.errors.clear()
        self.assertEqual((await self.post()).status, 503)
        await self.client.post("/reset", headers=AUTH)
        self.assertEqual((await self.post()).status, 200)

    async def test_bad_input_not_retried(self):
        self.errors["workspace-1"] = (400, "context overflow")
        self.assertEqual((await self.post()).status, 400)
        self.assertEqual(len(self.calls), 1)

    async def test_container_failure_and_parallel_wake(self):
        self.errors["workspace-1"] = (502, "gateway")
        self.assertEqual((await self.post()).status, 200)
        self.router.pool[1].ready = 0
        await asyncio.gather(*(self.post() for _ in range(4)))
        self.assertEqual(self.health, ["workspace-1", "workspace-2", "workspace-2"])

    async def test_redirect(self):
        self.redirect = True
        self.assertEqual((await (await self.post()).json())["method"], "GET")

    async def test_loading(self):
        self.loading = True
        self.assertEqual((await self.post()).status, 200)
        self.assertEqual(self.health, ["workspace-1", "workspace-1"])

    async def test_usage_threshold(self):
        proc = AsyncMock()
        proc.returncode = 0
        proc.communicate.return_value = ('{"month":"%s","usd":30}' % month(), None)
        self.router.cfg["monthly_usage_limit_usd"] = 30
        with patch("router.asyncio.create_subprocess_exec", return_value=proc):
            await self.router.costs(self.router.pool[0])
        self.assertEqual((await (await self.post()).json())["backend"], "workspace-2")
        self.assertEqual(self.health, ["workspace-2"])

    async def test_messages_and_tools(self):
        tool = {"name": "lookup", "input_schema": {"type": "object"}}
        for path in [MSG, MSG + "/count_tokens"]:
            self.assertEqual((await self.post(path, tools=[tool], max_tokens=32768)).status, 200)
            self.assertEqual(self.calls[-1], ("workspace-1", path, {**DATA, "model": MODEL,
                                                           "max_tokens": 32768, "tools": [tool]}))

    async def test_streams(self):
        for path, wire in [(MSG, b'event: content_block_delta\ndata: {"delta":{"type":"input_json_delta"}}\n\n'),
                           (CHAT, b'data: {"choices":[{"delta":{"tool_calls":[]}}]}\n\ndata: [DONE]\n\n')]:
            self.stream = wire
            resp = await self.post(path, stream=True)
            self.assertEqual(await resp.read(), wire)
            self.assertTrue(self.calls[-1][-1]["stream"])
