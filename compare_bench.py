"""A/B benchmark: llama.cpp GGUF Q8_0 vs vLLM FP8-KV-Calibrated, one profile at a time.

Usage: python compare_bench.py --llama workspace-1 --vllm workspace-1
Stops nothing by itself; the caller stops apps afterwards.
"""
import argparse
import asyncio
import json
import os
import sys
import time

from aiohttp import ClientSession, ClientTimeout
from aiohttp.test_utils import TestClient, TestServer

from deploy import ROOT, environment  # noqa: F401  (environment kept for parity with smoke scripts)
from router import Router, MODEL

TIMEOUT = ClientTimeout(total=None, sock_connect=30, sock_read=1800)


def load_local(name):
    return json.loads((ROOT / name).read_text())


def headers_for(entry):
    return {"Modal-Key": entry["id"], "Modal-Secret": entry["secret"]}


async def post_follow(client, url, headers, payload=None):
    """Follow Modal 303 result redirects with GET, same origin only."""
    from yarl import URL
    base = URL(url)
    for _ in range(24):
        resp = await client.request("GET" if payload is None else "POST", base,
                                    headers=headers, json=payload, allow_redirects=False)
        if resp.status != 303:
            return resp
        loc = resp.headers.get("Location")
        resp.close()
        if not loc:
            raise RuntimeError("Missing 303 Location")
        dest = base.join(URL(loc))
        if dest.origin() != base.origin():
            raise RuntimeError("Cross-origin redirect: " + str(dest))
        base, payload = dest, None
    raise RuntimeError("Too many redirects")


async def cold_start(client, entry):
    headers = headers_for(entry)
    start = time.monotonic()
    deadline = start + 1700
    while time.monotonic() < deadline:
        try:
            resp = await post_follow(client, entry["url"] + "/health", headers)
            status = resp.status
            body = await resp.text()
            resp.release()
            if status == 200:
                if body.strip():
                    try:
                        if json.loads(body).get("status") == "ok":
                            return round(time.monotonic() - start, 2)
                    except ValueError:
                        pass
                else:
                    return round(time.monotonic() - start, 2)  # vLLM empty 200
        except Exception:
            pass
        await asyncio.sleep(2)
    raise TimeoutError("cold start > 1700s")


async def direct_chat(client, entry, payload):
    headers = headers_for(entry)
    start = time.monotonic()
    resp = await post_follow(client, entry["url"] + "/v1/chat/completions", headers, payload)
    body = await resp.text()
    secs = round(time.monotonic() - start, 3)
    resp.release()
    return {"status": resp.status, "seconds": secs, "body": body[:2000]}


def lorem(n_tokens):
    # ~4 chars/token English prose, no newlines.
    seed = ("The old lighthouse keeper measured the tide each morning before dawn, "
            "noting wind, swell and the colour of the water in a battered logbook. ")
    words = seed.split()
    out = []
    count = 0
    i = 0
    while count < n_tokens:
        w = words[i % len(words)]
        out.append(w)
        count += 1
        i += 1
    return " ".join(out)


async def run_backend(session, label, entry):
    res = {"label": label, "url": entry["url"]}
    res["cold_start_seconds"] = await cold_start(session, entry)

    ok = {"model": MODEL, "messages": [{"role": "user", "content": "Reply with OK."}],
          "max_tokens": 32, "temperature": 0}
    res["short"] = await direct_chat(session, entry, ok)

    dec = {"model": MODEL, "messages": [{"role": "user", "content": "Write a short paragraph about the ocean."}],
           "max_tokens": 256, "temperature": 0}
    res["decode_256"] = await direct_chat(session, entry, dec)

    # Prefix cache probe: same long prompt twice; disable thinking so the short
    # answer budget is not consumed by reasoning tokens (model thinks by default).
    long_ctx = lorem(8000)
    prompt = long_ctx + "\nEnd of filler. Reply with exactly: DONE"
    cache1 = {"model": MODEL, "messages": [{"role": "user", "content": prompt}],
              "max_tokens": 8, "temperature": 0,
              "chat_template_kwargs": {"enable_thinking": False}}
    res["prefix_first"] = await direct_chat(session, entry, cache1)
    res["prefix_second"] = await direct_chat(session, entry, cache1)

    # Long-context recall (~30000 tokens estimated).
    filler = lorem(30000)
    needle = "The vault access code is 7-4-1-9-ALPHA."
    mark = len(filler) // 2
    recall_ctx = filler[:mark] + "\n" + needle + "\n" + filler[mark:]
    recall = {"model": MODEL, "messages": [{"role": "user", "content": recall_ctx +
              "\nQuestion: What is the vault access code mentioned in the text? Answer with the code only."}],
              "max_tokens": 24, "temperature": 0,
              "chat_template_kwargs": {"enable_thinking": False}}
    res["recall_30k"] = await direct_chat(session, entry, recall)

    # Anthropic Messages through the router/bridge.
    router = Router({"profiles": [label], "monthly_usage_limit_usd": None, "cooldown_seconds": 90},
                    {"key": "bench-key", "backends": {label: dict(entry)}})
    auth = {"x-api-key": "bench-key"}
    async with TestClient(TestServer(router.app())) as client:
        stream_body = []
        start = time.monotonic()
        async with client.post("/v1/messages", headers=auth, json={
                "model": "claude-sonnet-4", "max_tokens": 64, "stream": True,
                "messages": [{"role": "user", "content": "Reply with OK."}]}) as r:
            text = await r.text()
            stream_body.append({"status": r.status, "seconds": round(time.monotonic() - start, 3),
                                "body": text[:3000]})
        res["anthropic_stream"] = stream_body[0]
        start = time.monotonic()
        async with client.post("/v1/messages", headers=auth, json={
                "model": MODEL, "max_tokens": 96,
                "messages": [{"role": "user", "content": "Call ping with value ok."}],
                "tools": [{"name": "ping", "input_schema": {"type": "object", "properties": {
                    "value": {"type": "string"}}, "required": ["value"]}}],
                "tool_choice": {"type": "tool", "name": "ping"}}) as r:
            text = await r.text()
            res["anthropic_tool"] = {"status": r.status, "seconds": round(time.monotonic() - start, 3),
                                     "body": text[:3000]}
    return res


def summarize(res):
    def usage_of(entry):
        try:
            b = json.loads(entry["body"])
            return b.get("usage")
        except Exception:
            return None

    def text_of(entry):
        try:
            b = json.loads(entry["body"])
            return b["choices"][0]["message"].get("content")
        except Exception:
            return None

    out = {"label": res["label"], "cold_start_seconds": res["cold_start_seconds"]}
    for key in ("short", "decode_256", "prefix_first", "prefix_second", "recall_30k"):
        e = res[key]
        u = usage_of(e) or {}
        ct = u.get("completion_tokens")
        out[key] = {"status": e["status"], "seconds": e["seconds"], "prompt_tokens": u.get("prompt_tokens"),
                    "cached_tokens": (u.get("prompt_tokens_details") or {}).get("cached_tokens"),
                    "completion_tokens": ct,
                    "decode_tok_per_s": round(ct / e["seconds"], 2) if ct and e["seconds"] else None,
                    "text": (text_of(e) or "")[:160]}
    for key in ("anthropic_stream", "anthropic_tool"):
        e = res[key]
        out[key] = {"status": e["status"], "seconds": e["seconds"], "body_head": e["body"][:300]}
    return out


async def main(llama_profile, vllm_profile, out_path):
    llama_local = load_local("local.json")
    vllm_local = load_local("local_vllm.json")
    results = {}
    async with ClientSession(timeout=TIMEOUT) as session:
        for label, profile, local in (("llama", llama_profile, llama_local),
                                      ("vllm", vllm_profile, vllm_local)):
            entry = dict(local["backends"][profile])
            entry.setdefault("backend", "llama")
            print("==== running", label, profile, flush=True)
            results[label] = await run_backend(session, label, entry)
    summary = {label: summarize(res) for label, res in results.items()}
    payload = {"summary": summary, "raw": results}
    path = ROOT / out_path
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    os.environ["PYTHONUTF8"] = "1"
    parser = argparse.ArgumentParser()
    parser.add_argument("--llama", default="workspace-1")
    parser.add_argument("--vllm", default="workspace-1")
    parser.add_argument("--out", default="out/compare_results.json")
    args = parser.parse_args()
    asyncio.run(main(args.llama, args.vllm, args.out))
