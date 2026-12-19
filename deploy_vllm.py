"""Deploy one explicit profile, with isolated credentials and independent config."""
import argparse
import json
import os
import secrets
import subprocess
import sys

from deploy import ROOT, environment

LOCAL = ROOT / "local_vllm.json"
APP = "qwen38-27b-q8-vllm"


def save(data):
    temporary = LOCAL.with_suffix(".tmp.json")
    temporary.write_text(json.dumps(data, indent=2))
    temporary.replace(LOCAL)


def install(profile):
    import modal
    data = json.loads(LOCAL.read_text()) if LOCAL.exists() else {"key": secrets.token_urlsafe(32), "backends": {}}
    entry = data["backends"].setdefault(profile, {"backend": "vllm"})
    if not entry.get("secret"):
        token = modal.Workspace.from_context().proxy_tokens.create()
        entry.update(id=token.token_id, secret=token.token_secret)
        save(data)
    if not entry.get("allowed"):
        try:
            modal.Workspace.from_context().proxy_tokens.allow(entry["id"], "main")
        except Exception as exc:
            if os.getenv("QWEN_MODAL_RBAC") == "1":
                raise
            print("Note: proxy_tokens.allow skipped:", exc, flush=True)
        entry["allowed"] = True
        save(data)
    subprocess.run([sys.executable, "-m", "modal", "deploy", "modal_qwen_vllm.py"], check=True, cwd=ROOT)
    print("CPU download:", modal.Function.from_name(APP, "download").remote(), flush=True)
    url = modal.Function.from_name(APP, "serve").get_web_url()
    if not url or not url.startswith("https://"):
        raise RuntimeError("Missing HTTPS endpoint")
    entry.update(url=url.rstrip("/"), backend="vllm")
    save(data)
    print(profile, entry["url"], flush=True)


if __name__ == "__main__":
    os.environ["PYTHONUTF8"] = "1"
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
        sys.stderr.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser()
    parser.add_argument("--profile", default="workspace-1")
    parser.add_argument("--install", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.install:
        install(args.profile)
    else:
        subprocess.run([sys.executable, __file__, "--install", "--profile", args.profile],
                       env=environment(args.profile), check=True)
