"""Non-overlapping Modal matrix app for llama.cpp MTP benchmarking (0/1/2/3 draft tokens)."""
import subprocess

import modal

import modal_qwen as _base

app = modal.App("bench-llama-mtp")
IMAGE = _base.image.add_local_python_source("modal_qwen")


def llama_bench_command(draft_max: int = 0, parallel: int = 4):
    cmd = [
        "/opt/llama/build/bin/llama-server",
        "--model", str(_base.model),
        "--host", "0.0.0.0",
        "--port", "8000",
        "--alias", "qwen38-27b-q8",
        "--fit", "off",
        "--n-gpu-layers", "999",
        "--flash-attn", "on",
        "--cache-type-k", "q8_0",
        "--cache-type-v", "q8_0",
        "--ctx-size", "1048576",
        "--parallel", str(parallel),
        "--no-kv-unified",
        "--cont-batching",
        "--cache-prompt",
        "--jinja",
        "--no-webui",
        "--batch-size", "2048",
        "--ubatch-size", "512",
        "--timeout", "3600",
        "--metrics",
    ]
    if draft_max > 0:
        cmd += ["--spec-type", "draft-mtp", "--spec-draft-n-max", str(draft_max)]
    return cmd


def _launch(draft_max: int):
    if not _base.model.exists() or _base.model.stat().st_size != _base.size:
        raise RuntimeError("Run deploy.py to populate the Volume")
    subprocess.run(["nvidia-smi"], check=False)
    cmd = llama_bench_command(draft_max=draft_max)
    print("llama-server launch:", cmd, flush=True)
    subprocess.Popen(cmd)


@app.function(
    image=IMAGE,
    volumes=_base.mount,
    gpu="RTX-PRO-6000",
    cpu=4,
    memory=49152,
    min_containers=0,
    max_containers=1,
    scaledown_window=60,
    timeout=1800,
)
@modal.concurrent(max_inputs=8)
@modal.web_server(8000, startup_timeout=900, requires_proxy_auth=True)
def serve_mtp0():
    _launch(0)


@app.function(
    image=IMAGE,
    volumes=_base.mount,
    gpu="RTX-PRO-6000",
    cpu=4,
    memory=49152,
    min_containers=0,
    max_containers=1,
    scaledown_window=60,
    timeout=1800,
)
@modal.concurrent(max_inputs=8)
@modal.web_server(8000, startup_timeout=900, requires_proxy_auth=True)
def serve_mtp1():
    _launch(1)


@app.function(
    image=IMAGE,
    volumes=_base.mount,
    gpu="RTX-PRO-6000",
    cpu=4,
    memory=49152,
    min_containers=0,
    max_containers=1,
    scaledown_window=60,
    timeout=1800,
)
@modal.concurrent(max_inputs=8)
@modal.web_server(8000, startup_timeout=900, requires_proxy_auth=True)
def serve_mtp2():
    _launch(2)


@app.function(
    image=IMAGE,
    volumes=_base.mount,
    gpu="RTX-PRO-6000",
    cpu=4,
    memory=49152,
    min_containers=0,
    max_containers=1,
    scaledown_window=60,
    timeout=1800,
)
@modal.concurrent(max_inputs=8)
@modal.web_server(8000, startup_timeout=900, requires_proxy_auth=True)
def serve_mtp3():
    _launch(3)
