import subprocess
from pathlib import Path

import modal

app = modal.App("qwen38-27b-q8")
volume = modal.Volume.from_name("qwen38-q8-c5d70cf0", create_if_missing=True)
mount = {"/models": volume}
repo = "DavidAU/Qwen3.8-27B-TURBO-Fable-Cold-Fusion-735-882-Heretic-Uncensored-NEO-CODER-MAX-MTP-GGUF"
revision = "c5d70cf08a2b0e4671e17cf2cc0ce3d822eae83a"
filename = "Qwen3.8-27B-TurboFCFusion-735-882-Here-Uncen-NEO-CODER-MAX-MTP-Q8_0.gguf"
size = 30_239_020_576
model = Path("/models") / filename


@app.function(image=modal.Image.debian_slim(python_version="3.12").pip_install(
    "huggingface_hub==0.36.0"), volumes=mount, timeout=7200,
    secrets=[modal.Secret.from_name("huggingface-secret")], cpu=2, memory=8192)
def download():
    from huggingface_hub import hf_hub_download

    if not model.exists() or model.stat().st_size != size:
        hf_hub_download(repo, filename, revision=revision, local_dir="/models", force_download=True)
    if model.stat().st_size != size:
        raise ValueError("Unexpected GGUF length")
    volume.commit()
    return model.stat().st_size


def compile_server():
    import os
    stubs = "/usr/local/cuda/lib64/stubs"
    os.environ["LIBRARY_PATH"] = stubs
    os.environ["LD_LIBRARY_PATH"] = stubs + ":" + os.getenv("LD_LIBRARY_PATH", "")
    subprocess.run(["cmake", "--build", "/opt/llama/build", "--target",
                    "llama-server", "--parallel", "12"], check=True)


image = (
    modal.Image.from_registry("nvidia/cuda:12.9.0-devel-ubuntu22.04", add_python="3.12")
    .entrypoint([])
    .apt_install("build-essential", "cmake", "git", "libssl-dev", "libcurl4-openssl-dev")
    .run_commands(
        "git init /opt/llama && cd /opt/llama && git fetch --depth 1 "
        "https://github.com/ggml-org/llama.cpp.git 58f0de9492395485068b76f02e19637bae171666 "
        "&& git checkout FETCH_HEAD",
        "ln -sf /usr/local/cuda/lib64/stubs/libcuda.so /usr/local/cuda/lib64/stubs/libcuda.so.1",
        "cmake -S /opt/llama -B /opt/llama/build -DGGML_CUDA=ON "
        "-DCMAKE_CUDA_ARCHITECTURES=120 -DGGML_NATIVE=OFF -DCMAKE_BUILD_TYPE=Release",
    )
    .run_function(compile_server, cpu=12, memory=49152, timeout=5400)
)


@app.function(image=image, volumes=mount, gpu="RTX-PRO-6000", cpu=4, memory=49152,
              min_containers=0, max_containers=1, scaledown_window=180, timeout=3600)
@modal.concurrent(max_inputs=5)
@modal.web_server(8000, startup_timeout=900, requires_proxy_auth=True)
def serve():
    if model.stat().st_size != size:
        raise RuntimeError("Run deploy.py to populate the Volume")
    subprocess.Popen([
        "/opt/llama/build/bin/llama-server", "--model", str(model),
        "--host", "0.0.0.0", "--port", "8000", "--alias", "qwen38-27b-q8",
        "--fit", "off", "--n-gpu-layers", "999", "--flash-attn", "on",
        "--cache-type-k", "q8_0", "--cache-type-v", "q8_0",
        "--ctx-size", "1048576", "--parallel", "4", "--no-kv-unified",
        "--cont-batching", "--cache-prompt", "--jinja", "--no-webui",
        "--batch-size", "2048", "--ubatch-size", "512", "--timeout", "3600",
    ])
