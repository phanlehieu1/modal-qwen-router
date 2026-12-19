"""Small live checks on one profile; always stops only this experiment's app."""
import argparse
import asyncio
import json
import os
import subprocess
import sys
import time

from aiohttp import ClientSession, ClientTimeout
from aiohttp.test_utils import TestClient, TestServer
from deploy import ROOT, environment
from deploy_vllm import APP, LOCAL
from router import Router, MODEL


async def smoke(profile, result):
    local = json.loads(LOCAL.read_text())
    backend = local["backends"][profile]
    headers = {"Modal-Key": backend["id"], "Modal-Secret": backend["secret"]}
    result.update(profile=profile, app=APP, checks=[])
    async with ClientSession(timeout=ClientTimeout(total=900)) as client:
        async with client.get(backend["url"] + "/health") as response:
            result["unauthenticated_health_status"] = response.status
            assert response.status in (401, 403), "Endpoint did not enforce proxy auth"
        start = time.monotonic()
        async with client.get(backend["url"] + "/health", headers=headers) as response:
            body = await response.text()
            result["checks"].append({"path": "/health", "status": response.status, "body": body[:1000],
                                     "seconds": round(time.monotonic() - start, 2)})
            assert response.status == 200, body[:1000]
        payload = {"model": MODEL, "messages": [{"role": "user", "content": "Reply with OK."}],
                   "max_tokens": 32, "temperature": 0, "chat_template_kwargs": {"enable_thinking": False}}
        async with client.post(backend["url"] + "/v1/chat/completions", headers=headers, json=payload) as response:
            body = await response.text()
            result["checks"].append({"path": "/v1/chat/completions", "status": response.status, "body": body[:4000]})
            assert response.status == 200, body[:1000]
            assert json.loads(body)["choices"][0]["message"].get("content"), "No generated text"
    router = Router({"profiles": [profile], "monthly_usage_limit_usd": None, "cooldown_seconds": 90}, local)
    async with TestClient(TestServer(router.app())) as client:
        auth = {"x-api-key": local["key"]}
        for stream in (False, True):
            async with client.post("/v1/messages", headers=auth, json={
                "model": "claude-sonnet-4", "max_tokens": 32, "stream": stream,
                "messages": [{"role": "user", "content": "Reply with OK."}]}) as response:
                body = await response.text()
                result["checks"].append({"path": "/v1/messages", "stream": stream,
                                         "status": response.status, "body": body[:5000]})
                assert response.status == 200, body[:1000]
                if stream:
                    assert "event: message_stop" in body and "event: error" not in body
                else:
                    assert json.loads(body)["content"], "No Anthropic content"
        async with client.post("/v1/messages", headers=auth, json={
            "model": MODEL, "max_tokens": 96,
            "messages": [{"role": "user", "content": "Call ping with value ok."}],
            "tools": [{"name": "ping", "input_schema": {"type": "object", "properties": {
                "value": {"type": "string"}}, "required": ["value"]}}],
            "tool_choice": {"type": "tool", "name": "ping"}}) as response:
            body = await response.text()
            result["checks"].append({"path": "/v1/messages", "tool": True, "status": response.status, "body": body[:4000]})
            assert response.status == 200, body[:1000]
            tool_resp = json.loads(body)
            assert any(b["type"] == "tool_use" for b in tool_resp["content"])
            assert tool_resp["stop_reason"] == "tool_use", tool_resp
    return result


if __name__ == "__main__":
    os.environ["PYTHONUTF8"] = "1"
    parser = argparse.ArgumentParser()
    parser.add_argument("--profile", default="workspace-1")
    args = parser.parse_args()
    (ROOT / "out").mkdir(parents=True, exist_ok=True)
    log = (ROOT / "out/vllm_gpu.log").open("w", encoding="utf-8")
    env = environment(args.profile)
    logs = subprocess.Popen([sys.executable, "-m", "modal", "app", "logs", APP, "--env", "main"],
                            env=env, stdout=log, stderr=subprocess.STDOUT)
    result = {}
    failed = False
    try:
        result = asyncio.run(smoke(args.profile, result))
        result["outcome"] = "passed"
    except Exception as exc:
        result.update(outcome="failed", error=f"{type(exc).__name__}: {exc}")
        failed = True
    finally:
        stop = subprocess.run([sys.executable, "-m", "modal", "app", "stop", APP, "--env", "main", "--yes"],
                              env=env, capture_output=True, text=True, encoding="utf-8", errors="replace")
        result["stop_exit_code"] = stop.returncode
        result["stop_output"] = stop.stdout + stop.stderr
        logs.terminate()
        logs.wait(timeout=15)
        log.close()
        (ROOT / "out/vllm_smoke.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
        print(json.dumps(result, indent=2))
    sys.exit(1 if failed or stop.returncode else 0)
