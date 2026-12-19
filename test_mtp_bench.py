import json
import unittest

from mtp_bench import (
    compute_llama_deltas,
    compute_vllm_deltas,
    extract_llama_spec_stats,
    parse_prometheus,
    parse_sse_stream,
)


class FakeStream:
    def __init__(self, chunks, clock=None):
        self.chunks = chunks
        self.clock = clock

    async def iter_any(self):
        for chunk in self.chunks:
            if self.clock is not None:
                self.clock.step()
            yield chunk


class FakeClock:
    def __init__(self, start=100.0, dt=0.1):
        self.t = start
        self.dt = dt

    def step(self):
        self.t += self.dt

    def now(self):
        return self.t


def sse_bytes(*items, done=True):
    parts = [("data: " + json.dumps(item, ensure_ascii=False) + "\n\n").encode("utf-8") for item in items]
    if done:
        parts.append(b"data: [DONE]\n\n")
    return b"".join(parts)


class MtpBenchTests(unittest.IsolatedAsyncioTestCase):
    def test_parse_prometheus_and_vllm_deltas(self):
        before_text = """
# HELP vllm:spec_decode_num_drafts Number of spec decoding drafts.
# TYPE vllm:spec_decode_num_drafts counter
vllm:spec_decode_num_drafts_total{engine="0",model_name="qwen38-27b-q8"} 10.0
vllm:spec_decode_num_draft_tokens_total{engine="0",model_name="qwen38-27b-q8"} 30.0
vllm:spec_decode_num_accepted_tokens_total{engine="0",model_name="qwen38-27b-q8"} 15.0
vllm:spec_decode_num_accepted_tokens_per_pos_total{engine="0",model_name="qwen38-27b-q8",position="0"} 8.0
vllm:spec_decode_num_accepted_tokens_per_pos_total{engine="0",model_name="qwen38-27b-q8",position="1"} 5.0
vllm:spec_decode_num_accepted_tokens_per_pos_total{engine="0",model_name="qwen38-27b-q8",position="2"} 2.0
vllm:prefix_cache_queries_total{engine="0",model_name="qwen38-27b-q8"} 1000.0
vllm:prefix_cache_hits_total{engine="0",model_name="qwen38-27b-q8"} 200.0
"""
        after_text = """
vllm:spec_decode_num_drafts_total{engine="0",model_name="qwen38-27b-q8"} 110.0
vllm:spec_decode_num_draft_tokens_total{engine="0",model_name="qwen38-27b-q8"} 330.0
vllm:spec_decode_num_accepted_tokens_total{engine="0",model_name="qwen38-27b-q8"} 195.0
vllm:spec_decode_num_accepted_tokens_per_pos_total{engine="0",model_name="qwen38-27b-q8",position="0"} 88.0
vllm:spec_decode_num_accepted_tokens_per_pos_total{engine="0",model_name="qwen38-27b-q8",position="1"} 65.0
vllm:spec_decode_num_accepted_tokens_per_pos_total{engine="0",model_name="qwen38-27b-q8",position="2"} 42.0
vllm:prefix_cache_queries_total{engine="0",model_name="qwen38-27b-q8"} 11000.0
vllm:prefix_cache_hits_total{engine="0",model_name="qwen38-27b-q8"} 9924.0
"""
        before = parse_prometheus(before_text)
        after = parse_prometheus(after_text)
        deltas = compute_vllm_deltas(before, after)

        self.assertEqual(deltas["num_drafts"], 100)
        self.assertEqual(deltas["num_draft_tokens"], 300)
        self.assertEqual(deltas["num_accepted_tokens"], 180)
        self.assertAlmostEqual(deltas["acceptance_rate"], 0.6, places=4)
        self.assertAlmostEqual(deltas["mean_acceptance_length"], 2.8, places=4)
        self.assertEqual(deltas["per_pos_accepted"], {"0": 80, "1": 60, "2": 40})
        self.assertEqual(deltas["per_pos_acceptance_rate"], {"0": 0.8, "1": 0.6, "2": 0.4})
        self.assertEqual(deltas["prefix_cache_queries"], 10000)
        self.assertEqual(deltas["prefix_cache_hits"], 9724)
        self.assertAlmostEqual(deltas["prefix_cache_hit_rate"], 0.9724, places=4)

    def test_compute_llama_deltas_and_timings(self):
        before = parse_prometheus(
            "llamacpp:spec_decode_num_drafts_total 0\n"
            "llamacpp:spec_decode_num_draft_tokens_total 0\n"
            "llamacpp:spec_decode_num_accepted_tokens_total 0\n"
            'llamacpp:spec_decode_num_accepted_tokens_per_pos_total{position="0"} 0\n'
        )
        after = parse_prometheus(
            "llamacpp:spec_decode_num_drafts_total 50\n"
            "llamacpp:spec_decode_num_draft_tokens_total 100\n"
            "llamacpp:spec_decode_num_accepted_tokens_total 65\n"
            'llamacpp:spec_decode_num_accepted_tokens_per_pos_total{position="0"} 40\n'
            'llamacpp:spec_decode_num_accepted_tokens_per_pos_total{position="1"} 25\n'
            "llamacpp:tokens_predicted_total 120\n"
            "llamacpp:tokens_predicted_seconds_total 2.0\n"
        )
        deltas = compute_llama_deltas(before, after)
        self.assertEqual(deltas["num_drafts"], 50)
        self.assertAlmostEqual(deltas["mean_acceptance_length"], 2.3, places=4)
        self.assertEqual(deltas["per_pos_acceptance_rate"], {"0": 0.8, "1": 0.5})
        self.assertEqual(deltas["avg_backend_tok_s"], 60.0)

        stats = extract_llama_spec_stats(
            {
                "cache_n": 100,
                "prompt_n": 20,
                "prompt_per_second": 2000.0,
                "predicted_n": 128,
                "predicted_ms": 2000.0,
                "predicted_per_second": 64.0,
                "draft_n": 120,
                "draft_n_accepted": 84,
            }
        )
        self.assertEqual(stats["predicted_per_second"], 64.0)
        self.assertEqual(stats["draft_n"], 120)
        self.assertEqual(stats["draft_n_accepted"], 84)
        self.assertAlmostEqual(stats["acceptance_rate"], 0.7, places=4)

    async def test_parse_sse_stream_fragmented(self):
        wire = sse_bytes(
            {"choices": [{"index": 0, "delta": {"role": "assistant"}}]},
            {"choices": [{"index": 0, "delta": {"content": "Hello"}}]},
            {"choices": [{"index": 0, "delta": {"content": " world"}, "finish_reason": "stop"}]},
            {
                "choices": [],
                "usage": {
                    "prompt_tokens": 500,
                    "completion_tokens": 11,
                    "prompt_tokens_details": {"cached_tokens": 480},
                },
                "timings": {"predicted_per_second": 55.5, "draft_n": 10, "draft_n_accepted": 6},
            },
        )
        # Split wire into arbitrary tiny fragments (including mid-UTF8/JSON boundaries)
        chunks = [wire[i : i + 17] for i in range(0, len(wire), 17)]
        clock = FakeClock(start=10.0, dt=0.05)
        stream = FakeStream(chunks, clock=clock)
        res = await parse_sse_stream(stream, t_start=10.0, clock=clock.now)

        self.assertEqual(res["content_preview"], "Hello world")
        self.assertEqual(res["completion_tokens"], 11)
        self.assertEqual(res["prompt_tokens"], 500)
        self.assertEqual(res["cached_tokens"], 480)
        self.assertEqual(res["finish_reason"], "stop")
        self.assertEqual(res["chunk_count"], 4)
        self.assertGreater(res["ttft_s"], 0.0)
        self.assertGreater(res["decode_s"], 0.0)
        self.assertAlmostEqual(res["true_decode_tok_s"], round(10 / res["decode_s"], 2), places=2)
        self.assertEqual(res["llama_stats"]["draft_n"], 10)
        self.assertEqual(res["llama_stats"]["draft_n_accepted"], 6)


if __name__ == "__main__":
    unittest.main()
