import asyncio
import json
import unittest
from unittest.mock import patch

from anthropic_bridge import to_openai, from_openai, stream_from_openai, estimate_tokens
import test_router as fixtures
from test_router import DATA, AUTH, MSG, CHAT
from aiohttp import web
from aiohttp.test_utils import TestServer


class Fragments:
    def __init__(self, wire):
        self.wire = wire

    async def iter_any(self):
        for i in range(0, len(self.wire), 3):
            yield self.wire[i:i + 3]


def wire(*items, done=True):
    data = b"".join(("data: " + json.dumps(item, ensure_ascii=False) + "\r\n\r\n").encode() for item in items)
    return data + (b"data: [DONE]\r\n\r\n" if done else b"")


def chunk(delta, finish=None):
    return {"choices": [{"index": 0, "delta": delta, "finish_reason": finish}]}


class BridgeTests(unittest.IsolatedAsyncioTestCase):
    def test_request_tools_and_options(self):
        request = {"model": "qwen38-27b-q8", "system": [{"type": "text", "text": "System", "cache_control": {"type": "ephemeral"}}],
            "messages": [{"role": "assistant", "content": [{"type": "tool_use", "id": "call1", "name": "read", "input": {"path": "a"}}]},
                         {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "call1", "content": [{"type": "text", "text": "gone"}], "is_error": True}, {"type": "text", "text": "Retry"}]}],
            "tools": [{"name": "read", "input_schema": {"type": "object"}}], "max_tokens": 50000,
            "stop_sequences": ["END"], "tool_choice": {"type": "tool", "name": "read", "disable_parallel_tool_use": True}, "stream": True}
        converted = to_openai(request)
        self.assertEqual(converted["messages"][0], {"role": "system", "content": "System"})
        self.assertEqual(converted["messages"][2]["role"], "tool")
        self.assertEqual(converted["messages"][2]["tool_call_id"], "call1")
        self.assertEqual(converted["messages"][3]["content"], "Retry")
        self.assertEqual(converted["max_tokens"], 50000)
        self.assertEqual(converted["stop"], ["END"])
        self.assertFalse(converted["parallel_tool_calls"])
        self.assertEqual(converted["tool_choice"]["function"]["name"], "read")
        self.assertTrue(converted["stream_options"]["include_usage"])

    def test_choice_variants_and_reject_media(self):
        for source, target in [("any", "required"), ("none", "none"), ("auto", "auto")]:
            self.assertEqual(to_openai({**DATA, "tool_choice": {"type": source}})["tool_choice"], target)
        with self.assertRaises(ValueError):
            to_openai({**DATA, "messages": [{"role": "user", "content": [{"type": "image"}]}]})

    def test_response_usage_and_tools(self):
        data = {"id": "completion1", "choices": [{"message": {"content": "Checking", "tool_calls": [
            {"id": "t1", "function": {"name": "read", "arguments": '{"path":"a"}'}}]}, "finish_reason": "tool_calls"}],
            "usage": {"prompt_tokens": 100, "completion_tokens": 9, "prompt_tokens_details": {"cached_tokens": 60}}}
        converted = from_openai(data, "alias")
        self.assertEqual(converted["content"][1]["input"], {"path": "a"})
        self.assertEqual(converted["stop_reason"], "tool_use")
        self.assertEqual(converted["usage"]["input_tokens"], 40)
        self.assertEqual(converted["usage"]["cache_read_input_tokens"], 60)
        self.assertGreater(estimate_tokens({**DATA, "tools": [{"name": "a" * 300}]}), estimate_tokens(DATA))

    async def test_fragmented_unicode_parallel_tools_and_usage(self):
        data = wire(chunk({"content": "Xin chào"}), chunk({"tool_calls": [
            {"index": 0, "id": "t1", "function": {"name": "re", "arguments": '{"p":'}},
            {"index": 1, "id": "t2", "function": {"name": "list", "arguments": "{}"}}]}),
            chunk({"tool_calls": [{"index": 0, "function": {"name": "ad", "arguments": '"a"}'}}]}, "tool_calls"),
            {"choices": [], "usage": {"prompt_tokens": 42, "completion_tokens": 17}})
        output = b"".join([x async for x in stream_from_openai(Fragments(data), "alias", 3)])
        events = [json.loads(part.split(b"data: ")[1]) for part in output.split(b"\n\n") if part]
        self.assertEqual(events[0]["type"], "message_start")
        starts = [e for e in events if e["type"] == "content_block_start"]
        self.assertEqual([e["index"] for e in starts], [0, 1, 2])
        self.assertEqual(starts[1]["content_block"]["name"], "read")
        self.assertEqual(events[-2]["usage"]["output_tokens"], 17)
        self.assertEqual(events[-2]["delta"]["stop_reason"], "tool_use")
        self.assertEqual(events[-1]["type"], "message_stop")

    async def test_truncated_stream_is_not_success(self):
        with self.assertRaises(ValueError):
            _ = [x async for x in stream_from_openai(Fragments(wire(chunk({"content": "partial"}), done=False)), "alias", 1)]

    async def test_forced_tool_choice_finish_stop_maps_to_tool_use(self):
        # vLLM returns finish_reason="stop" when tool_choice forces a named tool.
        nonstream = {"id": "c1", "choices": [{"message": {"content": None, "tool_calls": [
            {"id": "t1", "function": {"name": "ping", "arguments": '{"value":"ok"}'}}]}, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 10, "completion_tokens": 5}}
        converted = from_openai(nonstream, "alias")
        self.assertEqual(converted["stop_reason"], "tool_use")
        stream_wire = wire(
            chunk({"tool_calls": [{"index": 0, "id": "t1", "function": {"name": "ping", "arguments": '{"value":'}}]}),
            chunk({"tool_calls": [{"index": 0, "id": "t1", "function": {"arguments": '"ok"}'}}]}, "stop"),
            {"choices": [], "usage": {"prompt_tokens": 10, "completion_tokens": 5}})
        output = b"".join([x async for x in stream_from_openai(Fragments(stream_wire), "alias", 1)])
        events = [json.loads(part.split(b"data: ")[1]) for part in output.split(b"\n\n") if part]
        starts = [e for e in events if e["type"] == "content_block_start"]
        self.assertEqual(starts[0]["content_block"]["id"], "t1")
        self.assertEqual(events[-2]["delta"]["stop_reason"], "tool_use")


class VllmRoutingTests(fixtures.TestRouter):
    # Inherit and rerun the original tests unchanged to protect the default path.
    async def test_vllm_count_is_local_and_auth_required(self):
        self.router.pool[0].kind = "vllm"
        response = await self.post(MSG + "/count_tokens")
        self.assertGreater((await response.json())["input_tokens"], 0)
        self.assertIn("estimate", response.headers["X-Token-Count-Method"])
        self.assertFalse(self.health)
        self.assertFalse(self.calls)
        self.assertEqual((await self.client.post(MSG + "/count_tokens", json=DATA)).status, 401)

    async def test_translation_failover_stream(self):
        for backend in self.router.pool:
            backend.kind = "vllm"
        self.errors["workspace-1"] = (402, "credit exhausted")
        self.stream = wire(chunk({"content": "Hello"}), chunk({}, "stop"),
                           {"choices": [], "usage": {"prompt_tokens": 2, "completion_tokens": 1}})
        response = await self.post(MSG, stream=True, max_tokens=77)
        body = await response.text()
        self.assertIn("event: message_stop", body)
        self.assertEqual(self.calls[-1][0], "workspace-2")
        self.assertEqual(self.calls[-1][1], CHAT)
        self.assertEqual(self.calls[-1][2]["max_tokens"], 77)
        self.assertEqual(self.router.pool[0].state(), "exhausted")

    async def test_stream_break_does_not_fail_over_after_output(self):
        self.router.pool[0].kind = "vllm"
        self.stream = wire(chunk({"content": "partial"}), done=False)
        body = await (await self.post(MSG, stream=True)).text()
        self.assertIn("event: error", body)
        self.assertNotIn("event: message_stop", body)
        self.assertEqual(len(self.calls), 1)

    async def test_unsupported_content_400_without_wake(self):
        self.router.pool[0].kind = "vllm"
        response = await self.post(MSG, messages=[{"role": "user", "content": [{"type": "image"}]}])
        self.assertEqual(response.status, 400)
        self.assertFalse(self.health)

    async def test_vllm_upstream_error_envelope(self):
        self.router.pool[0].kind = "vllm"
        self.errors["workspace-1"] = (400, "context overflow")
        response = await self.post(MSG)
        self.assertEqual(response.status, 400)
        self.assertEqual((await response.json())["type"], "error")
        self.assertEqual(len(self.calls), 1)

    async def test_empty_health_and_nonstream_response(self):
        seen = []
        async def backend(request):
            if request.path == "/health":
                return web.Response(status=200)
            seen.append(await request.json())
            return web.json_response({"id": "test", "choices": [{"message": {"content": "OK"},
                "finish_reason": "length"}], "usage": {"prompt_tokens": 10, "completion_tokens": 2}})
        app = web.Application()
        app.router.add_route("*", "/{tail:.*}", backend)
        server = TestServer(app)
        await server.start_server()
        self.addAsyncCleanup(server.close)
        self.router.pool[0].kind = "vllm"
        self.router.pool[0].url = str(server.make_url("/")).rstrip("/")
        response = await self.post(MSG, max_tokens=2)
        result = await response.json()
        self.assertEqual(result["type"], "message")
        self.assertEqual(result["content"], [{"type": "text", "text": "OK"}])
        self.assertEqual(result["stop_reason"], "max_tokens")
        self.assertEqual(seen[0]["model"], "qwen38-27b-q8")
        self.assertFalse(seen[0]["chat_template_kwargs"]["enable_thinking"])

    def test_modal_vllm_server_command_and_cache_mounts(self):
        import modal_qwen_vllm

        default_cmd = modal_qwen_vllm.server_command()
        self.assertNotIn("--enforce-eager", default_cmd)
        self.assertNotIn("--language-model-only", default_cmd)
        self.assertIn("--limit-mm-per-prompt", default_cmd)
        idx_mm = default_cmd.index("--limit-mm-per-prompt")
        self.assertEqual(json.loads(default_cmd[idx_mm + 1]), {"image": 4, "video": 0})
        self.assertNotIn("--per-request-spec-decode-metrics", default_cmd)
        self.assertIn("--max-cudagraph-capture-size", default_cmd)
        idx_cg = default_cmd.index("--max-cudagraph-capture-size")
        self.assertEqual(default_cmd[idx_cg + 1], "32")
        self.assertIn("--speculative-config", default_cmd)
        idx_sc = default_cmd.index("--speculative-config")
        self.assertEqual(json.loads(default_cmd[idx_sc + 1]), {"method": "mtp", "num_speculative_tokens": 3})

        eager_cmd = modal_qwen_vllm.server_command(mtp_tokens=0, enforce_eager=True, vision=False)
        self.assertIn("--enforce-eager", eager_cmd)
        self.assertIn("--language-model-only", eager_cmd)
        self.assertNotIn("--limit-mm-per-prompt", eager_cmd)
        self.assertNotIn("--max-cudagraph-capture-size", eager_cmd)
        self.assertNotIn("--speculative-config", eager_cmd)
        self.assertNotIn("--per-request-spec-decode-metrics", eager_cmd)

        self.assertIn("/models", modal_qwen_vllm.serve_mounts)
        self.assertIn("/cache", modal_qwen_vllm.serve_mounts)
        self.assertEqual(modal_qwen_vllm.LOCAL_CACHE_DIR.as_posix(), "/tmp/vllm_cache")
        k1 = modal_qwen_vllm.cache_bundle_name("img", "rev", 3, 4, False, 32, "RTX-PRO-6000")
        k2 = modal_qwen_vllm.cache_bundle_name("img", "rev", 3, 4, False, 32, "RTX-PRO-6000")
        k3 = modal_qwen_vllm.cache_bundle_name("img", "rev", 0, 4, False, 32, "RTX-PRO-6000")
        k4 = modal_qwen_vllm.cache_bundle_name("img", "rev", 3, 4, True, 32, "RTX-PRO-6000")
        k5 = modal_qwen_vllm.cache_bundle_name("img", "rev", 3, 4, False, 32, "RTX-PRO-6000", vision=False)
        self.assertEqual(k1, k2)
        self.assertTrue(k1.endswith(".tar"))
        self.assertNotEqual(k1, k3)
        self.assertNotEqual(k1, k4)
        self.assertNotEqual(k1, k5)

    async def test_wake_and_passive_health_gpu_state(self):
        self.assertEqual((await self.client.post("/wake")).status, 401)
        passive = await (await self.client.get("/health", headers=fixtures.AUTH)).json()
        self.assertFalse(self.health)
        self.assertEqual(passive["warm_seconds"], 120)
        ws = passive["workspaces"]["workspace-1"]
        self.assertFalse(ws["warm"])
        self.assertFalse(ws["waking"])
        self.assertEqual(ws["active_requests"], 0)
        self.assertEqual(ws["ready_remaining_seconds"], 0)
        self.assertIsNone(ws["last_contact_seconds"])

        gate = asyncio.Event()
        stream_gate = asyncio.Event()

        async def slow_backend(request):
            if request.path == "/health":
                await gate.wait()
                return web.Response(status=200)
            resp = web.StreamResponse(headers={"Content-Type": "text/event-stream"})
            await resp.prepare(request)
            await resp.write(b'data: {"choices":[{"delta":{"content":"hi"}}]}\n\n')
            await stream_gate.wait()
            await resp.write(b"data: [DONE]\n\n")
            return resp

        app = web.Application()
        app.router.add_route("*", "/{tail:.*}", slow_backend)
        server = TestServer(app)
        await server.start_server()
        self.addAsyncCleanup(server.close)
        self.router.pool[0].kind = "vllm"
        self.router.pool[0].url = str(server.make_url("/")).rstrip("/")

        waking = await (await self.client.post("/wake", headers=fixtures.AUTH)).json()
        self.assertTrue(waking["workspaces"]["workspace-1"]["waking"])
        self.assertFalse(waking["workspaces"]["workspace-1"]["warm"])

        gate.set()
        await self.router.pool[0].wake_task
        warmed = await (await self.client.get("/health", headers=fixtures.AUTH)).json()
        self.assertTrue(warmed["workspaces"]["workspace-1"]["warm"])
        self.assertFalse(warmed["workspaces"]["workspace-1"]["waking"])
        self.assertGreater(warmed["workspaces"]["workspace-1"]["ready_remaining_seconds"], 0)
        self.assertIsNotNone(warmed["workspaces"]["workspace-1"]["last_contact_seconds"])

        req_task = asyncio.create_task(self.post(fixtures.CHAT, stream=True))
        await asyncio.sleep(0.05)
        mid = await (await self.client.get("/health", headers=fixtures.AUTH)).json()
        self.assertEqual(mid["workspaces"]["workspace-1"]["active_requests"], 1)
        stream_gate.set()
        resp = await req_task
        await resp.text()
        after = await (await self.client.get("/health", headers=fixtures.AUTH)).json()
        self.assertEqual(after["workspaces"]["workspace-1"]["active_requests"], 0)

        reset = await (await self.client.post("/reset", headers=fixtures.AUTH)).json()
        self.assertEqual(reset["workspaces"]["workspace-1"]["state"], "unprobed")
        self.assertFalse(reset["workspaces"]["workspace-1"]["warm"])

    async def test_stop_gpu_cancels_wake_and_stops_containers(self):
        self.assertEqual((await self.client.post("/stop")).status, 401)

        gate = asyncio.Event()
        entered = asyncio.Event()

        async def slow_health(request):
            entered.set()
            await gate.wait()
            return web.Response(status=200)

        app = web.Application()
        app.router.add_route("*", "/{tail:.*}", slow_health)
        server = TestServer(app)
        await server.start_server()
        self.addAsyncCleanup(server.close)
        self.addCleanup(gate.set)
        self.router.pool[0].kind = "vllm"
        self.router.pool[0].app_name = "qwen38-27b-q8-vllm"
        self.router.pool[0].url = str(server.make_url("/")).rstrip("/")

        waking = await (await self.client.post("/wake", headers=fixtures.AUTH)).json()
        self.assertTrue(waking["workspaces"]["workspace-1"]["waking"])
        wake_task = self.router.pool[0].wake_task
        self.assertIsNotNone(wake_task)
        await asyncio.wait_for(entered.wait(), 2)

        async def fake_stop(backend):
            self.assertEqual(backend.name, "workspace-1")
            self.assertTrue(self.router.pool[0].stopping)
            wake_during_stop = await (await self.client.post("/wake", headers=fixtures.AUTH)).json()
            self.assertTrue(wake_during_stop["workspaces"]["workspace-1"]["stopping"])
            self.assertFalse(wake_during_stop["workspaces"]["workspace-1"]["waking"])
            return {"app": "qwen38-27b-q8-vllm", "stopped": ["ta-123"], "remaining": 0, "errors": []}

        with patch.object(self.router, "_run_stop_containers", side_effect=fake_stop):
            resp = await self.client.post("/stop", headers=fixtures.AUTH)
            self.assertEqual(resp.status, 200)
            body = await resp.json()

        self.assertEqual(body["stop"]["stopped"], ["ta-123"])
        self.assertEqual(body["stop"]["remaining"], 0)
        ws = body["workspaces"]["workspace-1"]
        self.assertEqual(ws["state"], "unprobed")
        self.assertFalse(ws["warm"])
        self.assertFalse(ws["waking"])
        self.assertFalse(ws["stopping"])
        self.assertTrue(wake_task.done())
        self.assertTrue(wake_task.cancelled())
        self.assertTrue(self.router.pool[0].wake_task is None or self.router.pool[0].wake_task.done())

    def test_deploy_app_container_ids_supports_modal_json_schemas(self):
        import deploy
        import subprocess

        payload = json.dumps([
            {"container_id": "ta-snake", "app_name": "qwen38-27b-q8-vllm"},
            {"Container ID": "ta-title", "App Name": "qwen38-27b-q8-vllm"},
            {"container_id": "ta-other", "app_name": "other-app"},
        ])
        mock_proc = subprocess.CompletedProcess(args=["modal"], returncode=0, stdout=payload, stderr="")
        with patch.object(deploy.subprocess, "run", return_value=mock_proc):
            self.assertEqual(deploy._app_container_ids("qwen38-27b-q8-vllm"), ["ta-snake", "ta-title"])


if __name__ == "__main__":
    unittest.main()
