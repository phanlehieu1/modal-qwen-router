"""Use separate processes because Modal reads profile credentials on import."""
import datetime as dt
import json
import os
from pathlib import Path
import secrets
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parent
LOCAL = ROOT / "local.json"
PROFILES = ("workspace-1", "workspace-2", "workspace-3", "workspace-4")


def settings():
    path = ROOT / "config.json"
    cfg = json.loads((path if path.exists() else ROOT / "config.example.json").read_text())
    if not isinstance(cfg.get("profiles"), list) or not cfg["profiles"]:
        raise ValueError("Expected at least one configured Modal profile")
    return cfg


def save(data):
    temp = LOCAL.with_suffix(".tmp.json")
    temp.write_text(json.dumps(data, indent=2))
    temp.replace(LOCAL)


def usage():
    import modal
    billing = modal.Workspace.from_context().billing
    hour = dt.datetime.now(dt.UTC).replace(minute=0, second=0, microsecond=0)
    today = hour.replace(hour=0)
    month = today.replace(day=1)
    rows = []
    if today > month:
        rows.extend(billing.report(start=month, end=today, resolution="d"))
    if hour > today:
        rows.extend(billing.report(start=today, end=hour, resolution="h"))
    print(json.dumps({"month": month.strftime("%Y-%m"), "usd": float(sum(r.cost for r in rows))}))


def install():
    import modal
    profile = os.environ["MODAL_PROFILE"]
    if profile not in settings()["profiles"]:
        raise ValueError("Unknown profile")
    data = json.loads(LOCAL.read_text()) if LOCAL.exists() else {
        "key": secrets.token_urlsafe(32), "backends": {}}
    entry = data["backends"].setdefault(profile, {})
    if not entry.get("secret"):
        tokens = modal.Workspace.from_context().proxy_tokens
        token = tokens.create()
        entry.update(id=token.token_id, secret=token.token_secret)
        save(data)
    if os.getenv("QWEN_MODAL_RBAC") == "1" and not entry.get("allowed"):
        modal.Workspace.from_context().proxy_tokens.allow(entry["id"], "main")
        entry["allowed"] = True
        save(data)
    subprocess.run([sys.executable, "-m", "modal", "deploy", "modal_qwen.py"], check=True, cwd=ROOT)
    app = "qwen38-27b-q8"
    print(profile, "GGUF bytes", modal.Function.from_name(app, "download").remote())
    url = modal.Function.from_name(app, "serve").get_web_url()
    if not url or not url.startswith("https://"):
        raise RuntimeError("Missing HTTPS endpoint")
    entry["url"] = url.rstrip("/")
    save(data)
    print(profile, entry["url"])


def _app_container_ids(app_name):
    """Return active Modal container IDs belonging to app_name."""
    proc = subprocess.run(
        [sys.executable, "-m", "modal", "container", "list", "--json"],
        capture_output=True, text=True, check=True,
    )
    rows = json.loads(proc.stdout or "[]")
    ids = []
    for row in rows:
        if not isinstance(row, dict):
            continue
        row_app = row.get("app_name") or row.get("App Name")
        cid = row.get("container_id") or row.get("Container ID")
        if row_app == app_name and cid:
            ids.append(cid)
    return ids


def stop_containers(app_name="qwen38-27b-q8-vllm"):
    """Stop active Modal containers for app_name and print a JSON summary."""
    cids = _app_container_ids(app_name)
    stopped = []
    errors = []
    for cid in cids:
        res = subprocess.run(
            [sys.executable, "-m", "modal", "container", "stop", "--yes", cid],
            capture_output=True, text=True,
        )
        combined = ((res.stdout or "") + "\n" + (res.stderr or "")).lower()
        if res.returncode != 0 and "already stopped" not in combined:
            errors.append((res.stderr or "").strip() or (res.stdout or "").strip() or f"exit {res.returncode}")
        else:
            stopped.append(cid)
    if stopped:
        deadline = time.monotonic() + 12
        remaining = len(_app_container_ids(app_name))
        while remaining > 0 and time.monotonic() < deadline:
            time.sleep(1)
            remaining = len(_app_container_ids(app_name))
    else:
        remaining = len(cids) if errors else 0
    print(json.dumps({"app": app_name, "stopped": stopped, "remaining": remaining, "errors": errors}))


def environment(profile):
    return dict(os.environ, MODAL_PROFILE=profile, MODAL_ENVIRONMENT="main")


if __name__ == "__main__":
    if sys.argv[1:] == ["usage"]:
        usage()
    elif sys.argv[1:] == ["install"]:
        install()
    elif len(sys.argv) >= 2 and sys.argv[1] == "stop":
        stop_containers(sys.argv[2] if len(sys.argv) >= 3 and sys.argv[2] else "qwen38-27b-q8-vllm")
    elif not sys.argv[1:]:
        failed = []
        for name in settings()["profiles"]:
            print("Deploying", name, flush=True)
            if subprocess.run([sys.executable, __file__, "install"], env=environment(name)).returncode:
                failed.append(name)
        if failed:
            sys.exit("Retry python deploy.py for failures in " + ", ".join(failed))
    else:
        sys.exit("Run python deploy.py")
