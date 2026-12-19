"""Independent, authenticated vLLM experiment; no llama.cpp resources reused."""
import hashlib
import json
import os
import shutil
import subprocess
import threading
import time
import urllib.request
from pathlib import Path

import modal

APP_NAME = "qwen38-27b-q8-vllm"
REPO = "cbert33/Qwen3.8-27B-TURBO-Fable-Cold-Fusion-735-882-Heretic-Uncensored-FP8-KV-Calibrated"
REVISION = "be66eb9b193b4aa9879bc13c391e8960a46f762b"
MODEL = Path("/models") / REVISION
VLLM_IMAGE = "vllm/vllm-openai:v0.34.0"
CACHE_VOLUME_NAME = "qwen38-vllm-cache"
VOLUME_CACHE_DIR = Path("/cache/bundles")
LOCAL_CACHE_DIR = Path("/tmp/vllm_cache")
LOCAL_CACHE_SUBDIRS = (
    LOCAL_CACHE_DIR / "xdg",
    LOCAL_CACHE_DIR / "vllm",
    LOCAL_CACHE_DIR / "flashinfer",
    LOCAL_CACHE_DIR / "flashinfer" / "autotune",
    LOCAL_CACHE_DIR / "triton",
    LOCAL_CACHE_DIR / "torchinductor",
    LOCAL_CACHE_DIR / "nv_compute",
)

app = modal.App(APP_NAME)
volume = modal.Volume.from_name("qwen38-fp8-cbert33", create_if_missing=True)
mount = {"/models": volume}
cache_volume = modal.Volume.from_name(CACHE_VOLUME_NAME, create_if_missing=True)
serve_mounts = {"/models": volume, "/cache": cache_volume}


@app.function(image=modal.Image.debian_slim(python_version="3.12").pip_install("huggingface_hub==0.36.0"),
              volumes=mount, secrets=[modal.Secret.from_name("huggingface-secret")],
              cpu=4, memory=8192, timeout=7200)
def download():
    """CPU only: individual pinned files, no snapshot_download or GPU snapshot."""
    from huggingface_hub import HfApi, hf_hub_download
    info = HfApi().model_info(REPO, revision=REVISION, files_metadata=True)
    selected = [f for f in info.siblings if f.rfilename.endswith((".json", ".jinja", ".safetensors", ".txt"))]
    for f in selected:
        path = MODEL / f.rfilename
        if not path.exists() or path.stat().st_size != f.size:
            hf_hub_download(REPO, f.rfilename, revision=REVISION, local_dir=str(MODEL))
        if path.stat().st_size != f.size:
            raise RuntimeError("Wrong file size: " + f.rfilename)
    index = json.loads((MODEL / "model.safetensors.index.json").read_text())
    for name in set(index["weight_map"].values()):
        if not (MODEL / name).is_file():
            raise RuntimeError("Missing indexed shard: " + name)
    (MODEL / "download.complete").write_text(REVISION)
    volume.commit()
    return {"revision": REVISION, "files": len(selected), "bytes": sum(f.size for f in selected)}


def server_command(mtp_tokens=3, max_seqs=4, enforce_eager=False, max_cudagraph_capture_size=32,
                   vision=True, max_images_per_prompt=4):
    command = [
        "vllm", "serve", str(MODEL),
        "--served-model-name", "qwen38-27b-q8", "--host", "0.0.0.0", "--port", "8000",
        "--dtype", "bfloat16", "--load-format", "safetensors",
        "--quantization", "compressed-tensors", "--kv-cache-dtype", "fp8_e4m3",
        "--max-model-len", "252000", "--max-num-seqs", str(max_seqs),
        "--gpu-memory-utilization", "0.90", "--enable-prefix-caching", "--enable-chunked-prefill",
        "--max-num-batched-tokens", "4096",
    ]
    if vision:
        command += ["--limit-mm-per-prompt", json.dumps({"image": int(max_images_per_prompt), "video": 0})]
    else:
        command.append("--language-model-only")
    if enforce_eager:
        command.append("--enforce-eager")
    else:
        command += ["--max-cudagraph-capture-size", str(max_cudagraph_capture_size)]
    command += ["--enable-auto-tool-choice", "--tool-call-parser", "qwen3_coder", "--reasoning-parser", "qwen3"]
    if mtp_tokens:
        command += ["--speculative-config", json.dumps({"method": "mtp", "num_speculative_tokens": mtp_tokens})]
    return command


# Build-time environment switches are captured in the deployed image, not read from local.json.
# vllm/vllm-openai:v0.34.0 installs /usr/bin/python3 (3.12) without a `python` symlink; Modal requires `python` on PATH.
image = (
    modal.Image.from_registry(VLLM_IMAGE)
    .entrypoint([])
    .run_commands("ln -sf $(command -v python3) /usr/local/bin/python && python --version")
    .env({
        "QWEN_VLLM_MTP_TOKENS": os.getenv("QWEN_VLLM_MTP_TOKENS", "3"),
        "QWEN_VLLM_MAX_SEQS": os.getenv("QWEN_VLLM_MAX_SEQS", "4"),
        "QWEN_VLLM_ENFORCE_EAGER": os.getenv("QWEN_VLLM_ENFORCE_EAGER", "0"),
        "QWEN_VLLM_MAX_CUDAGRAPH_CAPTURE_SIZE": os.getenv("QWEN_VLLM_MAX_CUDAGRAPH_CAPTURE_SIZE", "32"),
        "QWEN_VLLM_VISION": os.getenv("QWEN_VLLM_VISION", "1"),
        "QWEN_VLLM_MAX_IMAGES": os.getenv("QWEN_VLLM_MAX_IMAGES", "4"),
        "QWEN_VLLM_GPU": os.getenv("QWEN_VLLM_GPU", "RTX-PRO-6000"),
        "HF_HUB_OFFLINE": "1",
        "TOKENIZERS_PARALLELISM": "false",
        "XDG_CACHE_HOME": "/tmp/vllm_cache/xdg",
        "VLLM_CACHE_ROOT": "/tmp/vllm_cache/vllm",
        "FLASHINFER_WORKSPACE_BASE": "/tmp/vllm_cache/flashinfer",
        "FLASHINFER_CACHE_DIR": "/tmp/vllm_cache/flashinfer",
        "VLLM_FLASHINFER_AUTOTUNE_CACHE_DIR": "/tmp/vllm_cache/flashinfer/autotune",
        "TRITON_CACHE_DIR": "/tmp/vllm_cache/triton",
        "TORCHINDUCTOR_CACHE_DIR": "/tmp/vllm_cache/torchinductor",
        "CUDA_CACHE_PATH": "/tmp/vllm_cache/nv_compute",
        "CUDA_CACHE_MAXSIZE": "2147483648",
    })
)


def cache_bundle_name(vllm_image, revision, mtp_tokens, max_seqs, enforce_eager, max_cudagraph_capture_size, gpu,
                      vision=True, max_images_per_prompt=4):
    raw = json.dumps(
        {
            "vllm_image": vllm_image,
            "revision": revision,
            "mtp_tokens": int(mtp_tokens),
            "max_seqs": int(max_seqs),
            "enforce_eager": bool(enforce_eager),
            "max_cudagraph_capture_size": int(max_cudagraph_capture_size),
            "gpu": str(gpu),
            "vision": bool(vision),
            "max_images_per_prompt": int(max_images_per_prompt) if vision else 0,
        },
        sort_keys=True,
    ).encode("utf-8")
    return f"vllm_cache_{hashlib.sha256(raw).hexdigest()[:12]}.tar"


def _ensure_local_cache_dirs():
    for path in LOCAL_CACHE_SUBDIRS:
        path.mkdir(parents=True, exist_ok=True)


def _restore_cache_tar(tar_path: Path) -> bool:
    _ensure_local_cache_dirs()
    try:
        if tar_path.is_file() and tar_path.stat().st_size > 0:
            t0 = time.monotonic()
            subprocess.run(["tar", "-xf", str(tar_path), "-C", str(LOCAL_CACHE_DIR)], check=True)
            dt = time.monotonic() - t0
            size_mb = tar_path.stat().st_size / (1024 * 1024)
            print(f"Restored compile cache {tar_path.name} ({size_mb:.1f} MiB) to {LOCAL_CACHE_DIR} in {dt:.2f}s", flush=True)
            _ensure_local_cache_dirs()
            return True
    except Exception as exc:
        print("Compile cache tar restore warning:", exc, flush=True)
        shutil.rmtree(LOCAL_CACHE_DIR, ignore_errors=True)
        _ensure_local_cache_dirs()
    return False


def _save_cache_tar_when_ready(tar_path: Path):
    try:
        deadline = time.monotonic() + 1150
        while time.monotonic() < deadline:
            try:
                with urllib.request.urlopen("http://127.0.0.1:8000/health", timeout=5) as resp:
                    if resp.status == 200:
                        break
            except Exception:
                pass
            time.sleep(2)
        else:
            print("Compile cache tar save skipped: /health timeout", flush=True)
            return

        try:
            body = json.dumps({
                "model": "qwen38-27b-q8",
                "messages": [{"role": "user", "content": "Reply with OK."}],
                "max_tokens": 8,
                "temperature": 0,
                "chat_template_kwargs": {"enable_thinking": False},
            }).encode("utf-8")
            req = urllib.request.Request(
                "http://127.0.0.1:8000/v1/chat/completions",
                data=body,
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=120) as resp:
                resp.read()
        except Exception as exc:
            print("Loopback warmup warning:", exc, flush=True)

        time.sleep(2)
        VOLUME_CACHE_DIR.mkdir(parents=True, exist_ok=True)
        t0 = time.monotonic()
        tmp_tar = tar_path.with_suffix(".tar.tmp")
        proc = subprocess.run(["tar", "-cf", str(tmp_tar), "-C", str(LOCAL_CACHE_DIR), "."], check=False)
        if proc.returncode not in (0, 1) or not tmp_tar.is_file() or tmp_tar.stat().st_size == 0:
            raise RuntimeError(f"tar pack failed (exit={proc.returncode})")
        tmp_tar.replace(tar_path)
        cache_volume.commit()
        dt = time.monotonic() - t0
        size_mb = tar_path.stat().st_size / (1024 * 1024)
        print(f"Saved compile cache {tar_path.name} ({size_mb:.1f} MiB) and committed in {dt:.2f}s", flush=True)
    except Exception as exc:
        print("Compile cache tar save warning:", exc, flush=True)


@app.function(image=image, volumes=serve_mounts, gpu=os.getenv("QWEN_VLLM_GPU", "RTX-PRO-6000"),
              cpu=8, memory=65536, min_containers=0, max_containers=1,
              scaledown_window=60, timeout=3600)
@modal.concurrent(max_inputs=8)
@modal.web_server(8000, startup_timeout=1200, requires_proxy_auth=True)
def serve():
    if not (MODEL / "download.complete").exists():
        raise RuntimeError("Run deploy_vllm.py CPU download first")
    mtp_tokens = int(os.environ["QWEN_VLLM_MTP_TOKENS"])
    max_seqs = int(os.environ["QWEN_VLLM_MAX_SEQS"])
    enforce_eager = os.environ.get("QWEN_VLLM_ENFORCE_EAGER", "0") == "1"
    max_cg = int(os.environ.get("QWEN_VLLM_MAX_CUDAGRAPH_CAPTURE_SIZE", "32"))
    vision = os.environ.get("QWEN_VLLM_VISION", "1") != "0"
    max_images = int(os.environ.get("QWEN_VLLM_MAX_IMAGES", "4"))
    gpu = os.environ.get("QWEN_VLLM_GPU", "RTX-PRO-6000")
    tar_path = VOLUME_CACHE_DIR / cache_bundle_name(
        VLLM_IMAGE, REVISION, mtp_tokens, max_seqs, enforce_eager, max_cg, gpu,
        vision=vision, max_images_per_prompt=max_images,
    )
    restored = _restore_cache_tar(tar_path)
    subprocess.run(["nvidia-smi"], check=True)
    command = server_command(
        mtp_tokens=mtp_tokens,
        max_seqs=max_seqs,
        enforce_eager=enforce_eager,
        max_cudagraph_capture_size=max_cg,
        vision=vision,
        max_images_per_prompt=max_images,
    )
    print("vLLM launch:", command, flush=True)
    subprocess.Popen(command)
    if not restored:
        threading.Thread(target=_save_cache_tar_when_ready, args=(tar_path,), daemon=True).start()
