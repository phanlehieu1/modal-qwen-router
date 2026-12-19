"""Non-overlapping Modal matrix app for vLLM CUDA-graph + MTP benchmarking (0/1/2/3 draft tokens)."""
import json
import subprocess

import modal

import modal_qwen_vllm as _base

app = modal.App("bench-vllm-mtp")
IMAGE = _base.image.add_local_python_source("modal_qwen_vllm")


def vllm_bench_command(
    mtp_tokens: int = 0,
    max_seqs: int = 4,
    max_cudagraph_capture_size: int = 32,
    cudagraph_mode: str | None = None,
):
    cmd = [
        "vllm", "serve", str(_base.MODEL),
        "--served-model-name", "qwen38-27b-q8",
        "--host", "0.0.0.0",
        "--port", "8000",
        "--dtype", "bfloat16",
        "--load-format", "safetensors",
        "--quantization", "compressed-tensors",
        "--kv-cache-dtype", "fp8_e4m3",
        "--max-model-len", "252000",
        "--max-num-seqs", str(max_seqs),
        "--gpu-memory-utilization", "0.90",
        "--enable-prefix-caching",
        "--enable-chunked-prefill",
        "--max-num-batched-tokens", "4096",
        "--language-model-only",
        "--max-cudagraph-capture-size", str(max_cudagraph_capture_size),
        "--enable-auto-tool-choice",
        "--tool-call-parser", "qwen3_coder",
        "--reasoning-parser", "qwen3",
    ]
    if cudagraph_mode:
        cmd += ["--compilation-config", json.dumps({"cudagraph_mode": cudagraph_mode})]
    if mtp_tokens:
        cmd += [
            "--speculative-config", json.dumps({"method": "mtp", "num_speculative_tokens": mtp_tokens}),
            "--per-request-spec-decode-metrics", "summary",
        ]
    return cmd


def _launch(mtp_tokens: int):
    if not (_base.MODEL / "download.complete").exists():
        raise RuntimeError("Run deploy_vllm.py CPU download first")
    subprocess.run(["nvidia-smi"], check=False)
    cmd = vllm_bench_command(mtp_tokens=mtp_tokens)
    print("vLLM launch:", cmd, flush=True)
    subprocess.Popen(cmd)


@app.function(
    image=IMAGE,
    volumes=_base.mount,
    gpu="RTX-PRO-6000",
    cpu=8,
    memory=65536,
    min_containers=0,
    max_containers=1,
    scaledown_window=60,
    timeout=1800,
)
@modal.concurrent(max_inputs=8)
@modal.web_server(8000, startup_timeout=1200, requires_proxy_auth=True)
def serve_cg_mtp0():
    _launch(0)


@app.function(
    image=IMAGE,
    volumes=_base.mount,
    gpu="RTX-PRO-6000",
    cpu=8,
    memory=65536,
    min_containers=0,
    max_containers=1,
    scaledown_window=60,
    timeout=1800,
)
@modal.concurrent(max_inputs=8)
@modal.web_server(8000, startup_timeout=1200, requires_proxy_auth=True)
def serve_cg_mtp1():
    _launch(1)


@app.function(
    image=IMAGE,
    volumes=_base.mount,
    gpu="RTX-PRO-6000",
    cpu=8,
    memory=65536,
    min_containers=0,
    max_containers=1,
    scaledown_window=60,
    timeout=1800,
)
@modal.concurrent(max_inputs=8)
@modal.web_server(8000, startup_timeout=1200, requires_proxy_auth=True)
def serve_cg_mtp2():
    _launch(2)


@app.function(
    image=IMAGE,
    volumes=_base.mount,
    gpu="RTX-PRO-6000",
    cpu=8,
    memory=65536,
    min_containers=0,
    max_containers=1,
    scaledown_window=60,
    timeout=1800,
)
@modal.concurrent(max_inputs=8)
@modal.web_server(8000, startup_timeout=1200, requires_proxy_auth=True)
def serve_cg_mtp3():
    _launch(3)
