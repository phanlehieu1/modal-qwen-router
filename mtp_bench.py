"""Parallel A/B MTP & CUDA-graph benchmark harness for llama.cpp and vLLM Modal endpoints.

Usage:
  python mtp_bench.py --backend-type vllm --creds local_vllm.json --profile workspace-1 ^
      --concurrency 2 --target vllm_cg_mtp0=https://... --out out/mtp_vllm_results.json
"""
import argparse
import asyncio
import json
import os
import re
import sys
import time
from collections import defaultdict
from pathlib import Path

from aiohttp import ClientSession, ClientTimeout
from yarl import URL

from router import MODEL

ROOT = Path(__file__).resolve().parent
TIMEOUT = ClientTimeout(total=None, sock_connect=30, sock_read=1800)

PROSE_PROMPT = (
    "Explain in clear technical detail how x86-64 4-level virtual memory paging works, "
    "covering CR3, PML4, PDPT, PD, PT, page table entry flags, huge pages, and TLB shootdowns across SMP cores."
)
CODE_STREAM_PROMPT = (
    "Write a complete, production-ready Python 3.12 module implementing a thread-safe TTL LRU cache "
    "using collections.OrderedDict and threading.RLock, with full type annotations, stats tracking, "
    "and a unittest test suite."
)
CODE_NONSTREAM_PROMPT = (
    "Write a complete single-header C++20 lock-free single-producer single-consumer ring buffer template "
    "with std::atomic indices, acquire/release memory ordering, cache-line padding, and a small main() self-test."
)
CONCURRENT_CODE_PROMPTS = [
    "Write a complete Python 3.12 implementation of a red-black tree supporting insertion and in-order traversal with node color validation.",
    "Write a complete C++20 recursive-descent JSON parser into a std::variant AST value type with clear error reporting.",
    "Write a complete thread-safe token bucket rate limiter in Python 3.12 supporting burst capacity, monotonic timing, and unit tests.",
    "Write a complete Python 3.12 implementation of Kahn's topological sort algorithm with cycle detection and deterministic lexicographical ordering.",
]

_PROM_LINE_RE = re.compile(
    r"^([a-zA-Z_:][a-zA-Z0-9_:]*)(?:\{([^}]*)\})?\s+([-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?|[+-]?Inf|NaN)(?:\s+[-+]?\d+)?$"
)
_PROM_LABEL_RE = re.compile(r'([a-zA-Z_][a-zA-Z0-9_]*)="((?:\\.|[^"\\])*)"')


def lorem(n_tokens):
    """Generate deterministic English filler (~n_tokens words)."""
    seed = (
        "The old lighthouse keeper measured the tide each morning before dawn, "
        "noting wind, swell and the colour of the water in a battered logbook. "
    )
    words = seed.split()
    return " ".join(words[i % len(words)] for i in range(n_tokens))


def load_creds(creds_path, profile):
    path = Path(creds_path)
    if not path.is_absolute():
        path = ROOT / path
    data = json.loads(path.read_text(encoding="utf-8"))
    entry = data["backends"][profile]
    return {"Modal-Key": entry["id"], "Modal-Secret": entry["secret"]}


def parse_prometheus(text):
    """Parse Prometheus text exposition into {(metric_name, frozenset(labels)): float}."""
    metrics = {}
    for raw in text.splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        m = _PROM_LINE_RE.match(line)
        if not m:
            continue
        name, raw_labels, raw_val = m.groups()
        labels = frozenset(_PROM_LABEL_RE.findall(raw_labels)) if raw_labels else frozenset()
        try:
            val = float(raw_val)
        except ValueError:
            continue
        metrics[(name, labels)] = val
    return metrics


def _sum_metric(metrics, candidate_names):
    total = 0.0
    found = False
    for (name, _labels), val in metrics.items():
        if name in candidate_names:
            total += val
            found = True
    return total if found else None


def _sum_by_label(metrics, candidate_names, label_key):
    sums = defaultdict(float)
    found = False
    for (name, labels), val in metrics.items():
        if name not in candidate_names:
            continue
        for k, v in labels:
            if k == label_key:
                sums[v] += val
                found = True
                break
    return dict(sums) if found else {}


def _delta(before, after, candidate_names):
    b = _sum_metric(before, candidate_names)
    a = _sum_metric(after, candidate_names)
    if a is None:
        return None
    return max(0.0, a - (b or 0.0))


def compute_vllm_deltas(before, after):
    """Compute speculative decoding & prefix cache counter deltas for vLLM."""
    drafts = _delta(before, after, ("vllm:spec_decode_num_drafts_total", "vllm:spec_decode_num_drafts"))
    draft_tokens = _delta(before, after, ("vllm:spec_decode_num_draft_tokens_total", "vllm:spec_decode_num_draft_tokens"))
    accepted = _delta(before, after, ("vllm:spec_decode_num_accepted_tokens_total", "vllm:spec_decode_num_accepted_tokens"))

    pos_names = ("vllm:spec_decode_num_accepted_tokens_per_pos_total", "vllm:spec_decode_num_accepted_tokens_per_pos")
    pos_before = _sum_by_label(before, pos_names, "position")
    pos_after = _sum_by_label(after, pos_names, "position")
    per_pos_accepted = {}
    per_pos_rate = {}
    for pos in sorted(pos_after, key=lambda s: int(s) if s.isdigit() else s):
        delta_pos = max(0.0, pos_after[pos] - pos_before.get(pos, 0.0))
        per_pos_accepted[pos] = int(round(delta_pos))
        if drafts and drafts > 0:
            per_pos_rate[pos] = round(delta_pos / drafts, 4)

    queries = _delta(before, after, ("vllm:prefix_cache_queries_total", "vllm:prefix_cache_queries"))
    hits = _delta(before, after, ("vllm:prefix_cache_hits_total", "vllm:prefix_cache_hits"))

    return {
        "num_drafts": int(round(drafts)) if drafts is not None else None,
        "num_draft_tokens": int(round(draft_tokens)) if draft_tokens is not None else None,
        "num_accepted_tokens": int(round(accepted)) if accepted is not None else None,
        "acceptance_rate": round(accepted / draft_tokens, 4) if accepted is not None and draft_tokens else None,
        "mean_acceptance_length": round(1.0 + accepted / drafts, 4) if accepted is not None and drafts else None,
        "per_pos_accepted": per_pos_accepted,
        "per_pos_acceptance_rate": per_pos_rate,
        "prefix_cache_queries": int(round(queries)) if queries is not None else None,
        "prefix_cache_hits": int(round(hits)) if hits is not None else None,
        "prefix_cache_hit_rate": round(hits / queries, 4) if hits is not None and queries else None,
    }


def compute_llama_deltas(before, after):
    """Compute speculative decoding & prompt cache deltas from llama-server /metrics."""
    drafts = _delta(before, after, ("llamacpp:spec_decode_num_drafts_total",))
    draft_tokens = _delta(before, after, ("llamacpp:spec_decode_num_draft_tokens_total",))
    accepted = _delta(before, after, ("llamacpp:spec_decode_num_accepted_tokens_total",))

    pos_names = ("llamacpp:spec_decode_num_accepted_tokens_per_pos_total",)
    pos_before = _sum_by_label(before, pos_names, "position")
    pos_after = _sum_by_label(after, pos_names, "position")
    per_pos_accepted = {}
    per_pos_rate = {}
    for pos in sorted(pos_after, key=lambda s: int(s) if s.isdigit() else s):
        delta_pos = max(0.0, pos_after[pos] - pos_before.get(pos, 0.0))
        per_pos_accepted[pos] = int(round(delta_pos))
        if drafts and drafts > 0:
            per_pos_rate[pos] = round(delta_pos / drafts, 4)

    prompt_eval = _delta(before, after, ("llamacpp:prompt_tokens_total",))
    prompt_cached = _delta(before, after, ("llamacpp:prompt_tokens_cached_total",))
    predicted = _delta(before, after, ("llamacpp:tokens_predicted_total",))
    predicted_s = _delta(before, after, ("llamacpp:tokens_predicted_seconds_total",))

    return {
        "num_drafts": int(round(drafts)) if drafts is not None else None,
        "num_draft_tokens": int(round(draft_tokens)) if draft_tokens is not None else None,
        "num_accepted_tokens": int(round(accepted)) if accepted is not None else None,
        "acceptance_rate": round(accepted / draft_tokens, 4) if accepted is not None and draft_tokens else None,
        "mean_acceptance_length": round(1.0 + accepted / drafts, 4) if accepted is not None and drafts else None,
        "per_pos_accepted": per_pos_accepted,
        "per_pos_acceptance_rate": per_pos_rate,
        "prompt_tokens_evaluated": int(round(prompt_eval)) if prompt_eval is not None else None,
        "prompt_tokens_cached": int(round(prompt_cached)) if prompt_cached is not None else None,
        "tokens_predicted": int(round(predicted)) if predicted is not None else None,
        "predicted_seconds": round(predicted_s, 3) if predicted_s is not None else None,
        "avg_backend_tok_s": round(predicted / predicted_s, 2) if predicted and predicted_s else None,
    }


def extract_llama_spec_stats(timings):
    """Extract backend timings and speculative acceptance metrics from a llama-server timings dict."""
    if not isinstance(timings, dict):
        return None
    draft_n = timings.get("draft_n")
    draft_acc = timings.get("draft_n_accepted")
    out = {
        "cache_n": timings.get("cache_n"),
        "prompt_n": timings.get("prompt_n"),
        "prompt_per_second": round(timings["prompt_per_second"], 2) if timings.get("prompt_per_second") is not None else None,
        "predicted_n": timings.get("predicted_n"),
        "predicted_ms": round(timings["predicted_ms"], 2) if timings.get("predicted_ms") is not None else None,
        "predicted_per_second": round(timings["predicted_per_second"], 2) if timings.get("predicted_per_second") is not None else None,
        "draft_n": draft_n,
        "draft_n_accepted": draft_acc,
        "acceptance_rate": round(draft_acc / draft_n, 4) if draft_n and draft_acc is not None else None,
    }
    return out


async def request_follow(client, method, url, headers, payload=None):
    """Execute HTTP request following same-origin Modal 303 redirects (switching to GET on redirect)."""
    base = URL(url)
    cur_method = method
    cur_payload = payload
    for _ in range(24):
        resp = await client.request(
            cur_method, base, headers=headers, json=cur_payload, allow_redirects=False
        )
        if resp.status != 303:
            return resp
        loc = resp.headers.get("Location")
        resp.release()
        if not loc:
            raise RuntimeError("Missing 303 Location header")
        dest = base.join(URL(loc))
        if dest.origin() != base.origin():
            raise RuntimeError(f"Cross-origin redirect refused: {dest}")
        base, cur_method, cur_payload = dest, "GET", None
    raise RuntimeError("Too many 303 redirects")


async def cold_start(client, url, headers, timeout_s=1500):
    """Poll /health until ready (200 OK empty for vLLM or JSON status=ok for llama-server)."""
    start = time.monotonic()
    deadline = start + timeout_s
    last_err = None
    while time.monotonic() < deadline:
        try:
            resp = await request_follow(client, "GET", url.rstrip("/") + "/health", headers)
            status = resp.status
            body = await resp.text()
            resp.release()
            if status == 200:
                if not body.strip():
                    return round(time.monotonic() - start, 2)
                try:
                    if json.loads(body).get("status") == "ok":
                        return round(time.monotonic() - start, 2)
                except ValueError:
                    pass
            elif status in (401, 403):
                raise RuntimeError(f"/health auth rejected with HTTP {status}: {body[:200]}")
            else:
                last_err = f"HTTP {status}: {body[:200]}"
        except RuntimeError:
            raise
        except Exception as exc:
            last_err = str(exc)
        await asyncio.sleep(2)
    raise TimeoutError(f"cold_start > {timeout_s}s (last={last_err})")


async def scrape_metrics(client, url, headers):
    try:
        resp = await request_follow(client, "GET", url.rstrip("/") + "/metrics", headers)
        status = resp.status
        text = await resp.text()
        resp.release()
        if status == 200:
            return parse_prometheus(text)
    except Exception:
        pass
    return None


async def fetch_json(client, method, url, headers, payload=None):
    resp = await request_follow(client, method, url, headers, payload)
    status = resp.status
    text = await resp.text()
    resp.release()
    return status, text


async def parse_sse_stream(resp, t_start, clock=time.monotonic):
    """Parse an OpenAI-compatible SSE stream, measuring TTFT and true decode rate."""
    stream = getattr(resp, "content", resp)
    buf = b""
    t_first_token = None
    t_end = None
    content_parts = []
    reasoning_parts = []
    usage = None
    timings = None
    finish_reason = None
    chunk_count = 0
    done = False

    def handle_line(raw_line):
        nonlocal t_first_token, t_end, usage, timings, finish_reason, chunk_count, done
        line = raw_line.decode("utf-8", errors="replace").strip()
        if not line or line.startswith(":") or not line.startswith("data:"):
            return
        data_str = line[5:].strip()
        if data_str == "[DONE]":
            done = True
            t_end = clock()
            return
        try:
            obj = json.loads(data_str)
        except ValueError:
            return
        chunk_count += 1
        if obj.get("usage"):
            usage = obj["usage"]
        if obj.get("timings"):
            timings = obj["timings"]
        for ch in obj.get("choices") or ():
            if ch.get("finish_reason") is not None:
                finish_reason = ch["finish_reason"]
            delta = ch.get("delta") or {}
            c_tok = delta.get("content")
            r_tok = delta.get("reasoning_content") or delta.get("reasoning")
            if c_tok:
                if t_first_token is None:
                    t_first_token = clock()
                content_parts.append(c_tok)
            if r_tok:
                if t_first_token is None:
                    t_first_token = clock()
                reasoning_parts.append(r_tok)

    async for raw in stream.iter_any():
        buf += raw
        while b"\n" in buf:
            raw_line, buf = buf.split(b"\n", 1)
            handle_line(raw_line)
            if done:
                break
        if done:
            break
    if not done and buf.strip():
        handle_line(buf)
    if t_end is None:
        t_end = clock()

    ct = (usage or {}).get("completion_tokens")
    pt = (usage or {}).get("prompt_tokens")
    cached = ((usage or {}).get("prompt_tokens_details") or {}).get("cached_tokens")
    ttft_s = round(t_first_token - t_start, 3) if t_first_token is not None else None
    decode_s = round(t_end - t_first_token, 3) if t_first_token is not None else None
    total_s = round(t_end - t_start, 3)
    true_decode_tok_s = (
        round((ct - 1) / decode_s, 2)
        if ct is not None and ct > 1 and decode_s is not None and decode_s > 0
        else None
    )
    e2e_tok_s = round(ct / total_s, 2) if ct is not None and total_s > 0 else None
    content = "".join(content_parts)
    reasoning = "".join(reasoning_parts)

    return {
        "ttft_s": ttft_s,
        "decode_s": decode_s,
        "total_s": total_s,
        "prompt_tokens": pt,
        "cached_tokens": cached,
        "completion_tokens": ct,
        "true_decode_tok_s": true_decode_tok_s,
        "e2e_tok_s": e2e_tok_s,
        "finish_reason": finish_reason,
        "chunk_count": chunk_count,
        "content_preview": content[:240],
        "reasoning_preview": reasoning[:160],
        "usage": usage,
        "llama_stats": extract_llama_spec_stats(timings) if timings else None,
    }


async def run_stream_chat(client, url, headers, payload):
    t_start = time.monotonic()
    resp = await request_follow(client, "POST", url.rstrip("/") + "/v1/chat/completions", headers, payload)
    status = resp.status
    if status != 200:
        err = await resp.text()
        resp.release()
        return {"status": status, "seconds": round(time.monotonic() - t_start, 3), "error": err[:600]}
    try:
        parsed = await parse_sse_stream(resp, t_start)
    finally:
        resp.release()
    parsed["status"] = status
    return parsed


async def run_nonstream_chat(client, url, headers, payload):
    t_start = time.monotonic()
    status, text = await fetch_json(client, "POST", url.rstrip("/") + "/v1/chat/completions", headers, payload)
    total_s = round(time.monotonic() - t_start, 3)
    if status != 200:
        return {"status": status, "total_s": total_s, "error": text[:600]}
    obj = json.loads(text)
    usage = obj.get("usage") or {}
    ct = usage.get("completion_tokens")
    pt = usage.get("prompt_tokens")
    cached = (usage.get("prompt_tokens_details") or {}).get("cached_tokens")
    choice = (obj.get("choices") or [{}])[0]
    msg = choice.get("message") or {}
    content = msg.get("content") or ""
    timings = obj.get("timings")
    llama_stats = extract_llama_spec_stats(timings) if timings else None
    spec_metrics = (obj.get("metrics") or {}).get("speculative_decoding")
    return {
        "status": status,
        "total_s": total_s,
        "prompt_tokens": pt,
        "cached_tokens": cached,
        "completion_tokens": ct,
        "e2e_tok_s": round(ct / total_s, 2) if ct is not None and total_s > 0 else None,
        "finish_reason": choice.get("finish_reason"),
        "content_preview": content[:240],
        "usage": usage,
        "llama_stats": llama_stats,
        "vllm_spec_metrics": spec_metrics,
        "raw_metrics": obj.get("metrics"),
    }


def base_payload(content, max_tokens, stream=False):
    payload = {
        "model": MODEL,
        "messages": [{"role": "user", "content": content}],
        "max_tokens": max_tokens,
        "temperature": 0,
        "stream": stream,
        "chat_template_kwargs": {"enable_thinking": False},
    }
    if stream:
        payload["stream_options"] = {"include_usage": True}
    return payload


async def benchmark_target(session, label, url, headers, backend_type):
    base = url.rstrip("/")
    res = {"label": label, "backend_type": backend_type, "url": base}
    t0 = time.monotonic()
    res["cold_start_seconds"] = await cold_start(session, base, headers)

    if backend_type == "llama":
        st_slots, txt_slots = await fetch_json(session, "GET", base + "/slots", headers)
        if st_slots == 200:
            try:
                slots = json.loads(txt_slots)
                res["slots_info"] = [
                    {k: s.get(k) for k in ("id", "n_ctx", "speculative", "is_processing")}
                    for s in slots
                ]
            except ValueError:
                res["slots_info_raw"] = txt_slots[:500]
        else:
            res["slots_info_error"] = {"status": st_slots, "body": txt_slots[:300]}

    # 1. Warmup (discarded from speed stats)
    res["warmup"] = await run_nonstream_chat(session, base, headers, base_payload("Reply with OK.", 16, stream=False))

    # 2. Scrape metrics_before
    metrics_before = await scrape_metrics(session, base, headers)

    # 3. decode_prose_512 (stream)
    res["decode_prose_512"] = await run_stream_chat(
        session, base, headers, base_payload(PROSE_PROMPT, 512, stream=True)
    )

    # 4. decode_code_512 (stream)
    res["decode_code_512"] = await run_stream_chat(
        session, base, headers, base_payload(CODE_STREAM_PROMPT, 512, stream=True)
    )

    # 5. decode_code_nonstream_512
    res["decode_code_nonstream_512"] = await run_nonstream_chat(
        session, base, headers, base_payload(CODE_NONSTREAM_PROMPT, 512, stream=False)
    )

    # 6. prefix_10k_first & prefix_10k_second (8000 words -> ~9728 tokens)
    prefix_prompt = lorem(8000) + "\nEnd of filler. Reply with exactly: DONE"
    p1 = await run_stream_chat(session, base, headers, base_payload(prefix_prompt, 16, stream=True))
    p1["done_ok"] = "DONE" in (p1.get("content_preview") or "")
    p2 = await run_stream_chat(session, base, headers, base_payload(prefix_prompt, 16, stream=True))
    p2["done_ok"] = "DONE" in (p2.get("content_preview") or "")
    res["prefix_10k_first"] = p1
    res["prefix_10k_second"] = p2

    # 7. recall_30k (30000 words + midpoint needle)
    filler = lorem(30000)
    needle = "The vault access code is 7-4-1-9-ALPHA."
    mark = len(filler) // 2
    recall_prompt = (
        filler[:mark]
        + "\n"
        + needle
        + "\n"
        + filler[mark:]
        + "\nQuestion: What is the vault access code mentioned in the text? Answer with the code only."
    )
    rec = await run_nonstream_chat(session, base, headers, base_payload(recall_prompt, 32, stream=False))
    rec["exact_match"] = "7-4-1-9-ALPHA" in (rec.get("content_preview") or "")
    res["recall_30k"] = rec

    # 8. concurrent_4x_code (4 parallel SSE streams)
    t_conc = time.monotonic()
    conc_runs = await asyncio.gather(
        *(run_stream_chat(session, base, headers, base_payload(p, 256, stream=True)) for p in CONCURRENT_CODE_PROMPTS)
    )
    wall_s = round(time.monotonic() - t_conc, 3)
    total_ct = sum(r.get("completion_tokens") or 0 for r in conc_runs)
    res["concurrent_4x_code"] = {
        "wall_s": wall_s,
        "total_completion_tokens": total_ct,
        "aggregate_tok_s": round(total_ct / wall_s, 2) if wall_s > 0 and total_ct > 0 else None,
        "requests": [
            {
                "status": r.get("status"),
                "ttft_s": r.get("ttft_s"),
                "decode_s": r.get("decode_s"),
                "completion_tokens": r.get("completion_tokens"),
                "true_decode_tok_s": r.get("true_decode_tok_s"),
                "llama_predicted_per_second": (r.get("llama_stats") or {}).get("predicted_per_second"),
                "error": r.get("error"),
            }
            for r in conc_runs
        ],
    }

    # 9. Scrape metrics_after & compute deltas
    metrics_after = await scrape_metrics(session, base, headers)
    if metrics_before is not None and metrics_after is not None:
        if backend_type == "vllm":
            res["vllm_metrics_delta"] = compute_vllm_deltas(metrics_before, metrics_after)
        else:
            res["llama_metrics_delta"] = compute_llama_deltas(metrics_before, metrics_after)

    res["total_elapsed_s"] = round(time.monotonic() - t0, 2)
    return res


def summarize_target(res):
    if res.get("error"):
        return {"label": res.get("label"), "error": res.get("error")}
    prose = res.get("decode_prose_512") or {}
    code_s = res.get("decode_code_512") or {}
    code_ns = res.get("decode_code_nonstream_512") or {}
    p1 = res.get("prefix_10k_first") or {}
    p2 = res.get("prefix_10k_second") or {}
    rec = res.get("recall_30k") or {}
    conc = res.get("concurrent_4x_code") or {}
    delta = res.get("vllm_metrics_delta") or res.get("llama_metrics_delta") or {}

    backend_decode = None
    if code_ns.get("llama_stats"):
        backend_decode = code_ns["llama_stats"].get("predicted_per_second")
    elif code_ns.get("e2e_tok_s") is not None:
        backend_decode = code_ns.get("e2e_tok_s")

    return {
        "label": res.get("label"),
        "cold_start_s": res.get("cold_start_seconds"),
        "slots_speculative": [s.get("speculative") for s in (res.get("slots_info") or [])] or None,
        "prose_true_decode_tok_s": prose.get("true_decode_tok_s"),
        "prose_ttft_s": prose.get("ttft_s"),
        "code_true_decode_tok_s": code_s.get("true_decode_tok_s"),
        "code_ttft_s": code_s.get("ttft_s"),
        "code_nonstream_tok_s": backend_decode,
        "code_nonstream_llama_stats": code_ns.get("llama_stats"),
        "code_nonstream_vllm_spec": code_ns.get("vllm_spec_metrics"),
        "prefix_10k_ttft_first_s": p1.get("ttft_s"),
        "prefix_10k_ttft_second_s": p2.get("ttft_s"),
        "prefix_10k_cached_tokens": p2.get("cached_tokens"),
        "prefix_10k_done_ok": p1.get("done_ok") and p2.get("done_ok"),
        "recall_30k_exact_match": rec.get("exact_match"),
        "recall_30k_preview": rec.get("content_preview"),
        "concurrent_4x_agg_tok_s": conc.get("aggregate_tok_s"),
        "concurrent_4x_wall_s": conc.get("wall_s"),
        "metrics_delta": delta,
    }


def parse_targets(items):
    parsed = []
    for item in items:
        if "=" not in item:
            raise ValueError(f"Expected label=url, got: {item}")
        label, url = item.split("=", 1)
        parsed.append((label.strip(), url.strip()))
    return parsed


async def run_all(targets, backend_type, creds_path, profile, concurrency, out_path):
    headers = load_creds(creds_path, profile)
    sem = asyncio.Semaphore(max(1, concurrency))
    results = {}

    async with ClientSession(timeout=TIMEOUT) as session:
        async def run_one(label, url):
            async with sem:
                print(f"[start] {label} -> {url}", flush=True)
                try:
                    results[label] = await benchmark_target(session, label, url, headers, backend_type)
                    print(f"[done]  {label} ({results[label].get('total_elapsed_s')}s)", flush=True)
                except Exception as exc:
                    results[label] = {
                        "label": label,
                        "backend_type": backend_type,
                        "url": url,
                        "error": f"{type(exc).__name__}: {exc}",
                    }
                    print(f"[fail]  {label}: {results[label]['error']}", flush=True)

        await asyncio.gather(*(run_one(label, url) for label, url in targets))

    ordered_results = {label: results[label] for label, _ in targets}
    summary = {label: summarize_target(ordered_results[label]) for label, _ in targets}
    payload = {"backend_type": backend_type, "profile": profile, "summary": summary, "raw": ordered_results}
    out = Path(out_path)
    if not out.is_absolute():
        out = ROOT / out
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(summary, indent=2, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    os.environ["PYTHONUTF8"] = "1"
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
        sys.stderr.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser()
    parser.add_argument("--target", action="append", required=True, help="label=url (repeatable)")
    parser.add_argument("--backend-type", choices=("llama", "vllm"), required=True)
    parser.add_argument("--creds", default="local_vllm.json")
    parser.add_argument("--profile", default="workspace-1")
    parser.add_argument("--concurrency", type=int, default=2)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    asyncio.run(
        run_all(parse_targets(args.target), args.backend_type, args.creds, args.profile, args.concurrency, args.out)
    )
