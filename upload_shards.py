#!/usr/bin/env python3
"""Stream a Hugging Face safetensors checkpoint into an Ollama blob store.

Ollama's MLX runner can quantize a BF16 checkpoint to ``nvfp4`` with
``POST /api/create``, but it reads the tensors from Ollama's own blob store
and ``ollama pull hf.co/...`` accepts only GGUF. When the Hugging Face
checkpoint uses the tensor names of an existing Ollama MLX model (for Qwen4,
the official key set that the huihui-ai abliterated release preserves), this
script bridges the gap:

  * reads the repo file list and LFS sha256 from the Hub API;
  * streams every ``.safetensors`` shard from the Hub straight into
    ``POST /api/blobs/sha256:<digest>`` (curl piped into curl, nothing kept
    on local disk);
  * downloads the small metadata files (config, tokenizer, chat template),
    hashes them locally and posts them the same way;
  * writes ``files.json`` and, with ``--base-tag``, ``create_request.json``
    cloning renderer, parser, template, sampling parameters, capabilities
    and required Ollama version from an existing tag on the server, so only
    the weights differ from that tag;
  * with ``--create``, posts the request and streams the create progress.

A blob already on the server is skipped (HEAD on its digest), so the script
resumes after an interruption. The resulting tag should still be verified
with ``/api/show`` and a smoke test.

Example, the Qwen4 abliterated tag on a 48 GB Mac mini (97 minutes of
upload at 14 to 19 MB/s plus about 14 minutes for the create):

    python3 upload_shards.py \\
        --repo huihui-ai/Huihui-Qwen4-35B-A3B-abliterated \\
        --model qwen4-abliterated:35b-a3b-nvfp4 \\
        --base-tag qwen4:35b-a3b-nvfp4 --quantize nvfp4 --create
"""

from __future__ import annotations

import argparse
import fnmatch
import hashlib
import json
import subprocess
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

TOKEN_PATH = Path("~/.cache/huggingface/token").expanduser()
HF_API = "https://huggingface.co/api/models"


def read_token() -> str:
    try:
        return TOKEN_PATH.read_text().strip()
    except FileNotFoundError:
        return ""


def curl_cfg(workdir: Path, token: str) -> Path:
    cfg = workdir / "curlrc"
    cfg.write_text(
        f'header = "Authorization: Bearer {token}"\n'
        if token
        else 'user-agent = "upload_shards.py"\n'
    )
    cfg.chmod(0o600)
    return cfg


def repo_siblings(repo: str, token: str) -> list[dict]:
    req = urllib.request.Request(f"{HF_API}/{repo}?blobs=true")
    if token:
        req.add_header("Authorization", f"Bearer {token}")
    with urllib.request.urlopen(req, timeout=60) as r:
        meta = json.load(r)
    return meta["siblings"]


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def blob_exists(api: str, digest: str) -> bool:
    req = urllib.request.Request(f"{api}/api/blobs/{digest}", method="HEAD")
    try:
        with urllib.request.urlopen(req, timeout=30) as r:
            return r.status == 200
    except urllib.error.HTTPError as e:
        if e.code == 404:
            return False
        raise


def stream_shard(
    repo: str, path: str, digest: str, size: int, api: str,
    workdir: Path, cfg: Path, retries: int, log,
) -> bool:
    """curl the shard from the Hub into curl POST of the blob, with retries."""
    url = f"https://huggingface.co/{repo}/resolve/main/{urllib.parse.quote(path)}"
    resp = workdir / "blob_resp.tmp"
    for attempt in range(1, retries + 1):
        t0 = time.time()
        dl = [
            "curl", "-sS", "-4", "-L", "-K", str(cfg),
            "--retry", "5", "--retry-delay", "5", "--connect-timeout", "30",
            "--speed-limit", "300000", "--speed-time", "90", "-m", "3600", url,
        ]
        up = [
            "curl", "-sS", "-X", "POST", "-T", "-",
            "-H", "Content-Type: application/octet-stream",
            "-m", "3600", "-o", str(resp), "-w", "%{http_code}",
            f"{api}/api/blobs/{digest}",
        ]
        p1 = subprocess.Popen(dl, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        p2 = subprocess.Popen(up, stdin=p1.stdout, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        p1.stdout.close()
        out2, err2 = p2.communicate()
        err1 = p1.stderr.read().decode()[-300:]
        rc1 = p1.wait()
        code = out2.decode().strip()
        elapsed = time.time() - t0
        if rc1 == 0 and p2.returncode == 0 and code in ("200", "201") and blob_exists(api, digest):
            log(f"OK {path} ({elapsed:.1f}s, {size / 1e6 / max(elapsed, 0.1):.1f} MB/s) {code}")
            return True
        body = resp.read_bytes()[:200] if resp.exists() else b""
        log(
            f"FAIL {path} attempt {attempt} rc1={rc1} rc2={p2.returncode} "
            f"code={code} resp={body!r} err1={err1!r} err2={err2.decode()[-200:]!r}"
        )
        time.sleep(5 * attempt)
    return False


def download_small(url: str, local: Path, cfg: Path) -> None:
    local.parent.mkdir(parents=True, exist_ok=True)
    tmp = local.with_suffix(local.suffix + ".part")
    subprocess.run(
        [
            "curl", "-sS", "-L", "-K", str(cfg),
            "--retry", "5", "--retry-delay", "5", "--connect-timeout", "30",
            "-m", "600", "-o", str(tmp), url,
        ],
        check=True,
    )
    tmp.replace(local)


def upload_local(local: Path, digest: str, api: str, workdir: Path) -> None:
    resp = workdir / "blob_resp.tmp"
    r = subprocess.run(
        [
            "curl", "-sS", "-X", "POST", "-T", str(local),
            "-H", "Content-Type: application/octet-stream",
            "-m", "600", "-o", str(resp), "-w", "%{http_code}",
            f"{api}/api/blobs/{digest}",
        ],
        capture_output=True,
    )
    code = r.stdout.decode().strip()
    if r.returncode != 0 or code not in ("200", "201") or not blob_exists(api, digest):
        body = resp.read_bytes()[:200] if resp.exists() else b""
        raise RuntimeError(
            f"blob upload failed for {local.name}: rc={r.returncode} code={code} resp={body!r}"
        )


def model_show(api: str, tag: str) -> dict:
    req = urllib.request.Request(
        f"{api}/api/show",
        data=json.dumps({"model": tag}).encode(),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=60) as r:
        return json.load(r)


def parse_parameters(text: str) -> dict:
    params: dict = {}
    for line in (text or "").splitlines():
        parts = line.split()
        if len(parts) != 2:
            continue
        key, raw = parts
        try:
            value: int | float | str = int(raw)
        except ValueError:
            try:
                value = float(raw)
            except ValueError:
                value = raw
        params[key] = value
    return params


def build_create_request(
    api: str, model: str, base_tag: str, quantize: str,
    files_map: dict[str, str], license_file: str | None,
) -> dict:
    request: dict = {
        "model": model,
        "files": files_map,
        "quantize": quantize,
        "stream": True,
    }
    show = model_show(api, base_tag)
    for key in ("renderer", "parser", "template"):
        if show.get(key):
            request[key] = show[key]
    params = parse_parameters(show.get("parameters", ""))
    if params:
        request["parameters"] = params
    # "completion" is implicit in a create request; the base tag's /api/show
    # lists it next to the optional capabilities.
    caps = [c for c in show.get("capabilities", []) if c != "completion"]
    if caps:
        request["capabilities"] = caps
    license_text = Path(license_file).read_text() if license_file else show.get("license")
    if license_text:
        request["license"] = license_text
    if show.get("requires"):
        request["requires"] = show["requires"]
    return request


def run_create(api: str, request: dict) -> None:
    req = urllib.request.Request(
        f"{api}/api/create",
        data=json.dumps(request).encode(),
        headers={"Content-Type": "application/json"},
    )
    last = None
    with urllib.request.urlopen(req) as r:
        for raw in r:
            line = raw.decode().strip()
            if not line:
                continue
            try:
                event = json.loads(line)
            except json.JSONDecodeError:
                print(line, flush=True)
                continue
            if "error" in event:
                raise SystemExit(f"create failed: {event['error']}")
            status = event.get("status", line)
            if status != last:
                print(f"  {status}", flush=True)
                last = status


def main() -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--repo", required=True, help="Hugging Face repo id, e.g. huihui-ai/Huihui-Qwen4-35B-A3B-abliterated")
    ap.add_argument("--model", required=True, help="Ollama tag to create, e.g. qwen4-abliterated:35b-a3b-nvfp4")
    ap.add_argument("--api", default="http://127.0.0.1:11434", help="Ollama base URL (default: %(default)s)")
    ap.add_argument("--base-tag", help="existing Ollama tag whose renderer, parser, template, parameters, capabilities and licence are cloned into create_request.json")
    ap.add_argument("--quantize", default="nvfp4", help="Ollama create quantization (default: %(default)s)")
    ap.add_argument("--small-globs", default="*.json,*.jinja", help="comma-separated globs for metadata files to upload alongside the shards (default: %(default)s)")
    ap.add_argument("--license-file", help="use this file's text as the create request licence instead of the base tag's")
    ap.add_argument("--workdir", default="ollama-upload", help="scratch directory for small files, resume state and logs (default: %(default)s)")
    ap.add_argument("--retries", type=int, default=6, help="attempts per shard (default: %(default)s)")
    ap.add_argument("--create", action="store_true", help="POST /api/create with the generated request and stream progress")
    args = ap.parse_args()

    api = args.api.rstrip("/")
    workdir = Path(args.workdir).expanduser()
    workdir.mkdir(parents=True, exist_ok=True)
    log_path = workdir / "upload.log"

    def log(msg: str) -> None:
        line = time.strftime("%H:%M:%S ") + msg
        with open(log_path, "a") as f:
            f.write(line + "\n")
        print(line, flush=True)

    token = read_token()
    cfg = curl_cfg(workdir, token)
    siblings = repo_siblings(args.repo, token)
    small_globs = [g.strip() for g in args.small_globs.split(",") if g.strip()]
    # Only top-level files belong to an Ollama create files map: nested
    # directories (e.g. huihui's abliterated-patch-all/) are not part of the
    # checkpoint. LFS shards carry their sha256 in the Hub metadata and are
    # streamed straight to the blob store; small files (and anything without
    # an LFS hash, which can only be below the Hub's 10 MB LFS threshold) are
    # downloaded, hashed locally and then uploaded.
    top = [s for s in siblings if "/" not in s["rfilename"]]
    shards = [
        s for s in top
        if s["rfilename"].endswith(".safetensors") and (s.get("lfs") or {}).get("sha256")
    ]
    small = [
        s for s in top
        if s not in shards
        and (
            s["rfilename"].endswith(".safetensors")
            or any(fnmatch.fnmatch(s["rfilename"], g) for g in small_globs)
        )
    ]
    if not shards and not small:
        raise SystemExit(f"{args.repo}: no files matched")

    done_path = workdir / "done.json"
    done: dict[str, str] = json.load(open(done_path)) if done_path.exists() else {}

    def save_done() -> None:
        done_path.write_text(json.dumps(done, indent=1, sort_keys=True))

    log(f"starting {len(shards)} shards + {len(small)} small files from {args.repo} to {api}, {len(done)} already recorded")
    t_all = time.time()

    for s in shards:
        path = s["rfilename"]
        digest = "sha256:" + s["lfs"]["sha256"]
        if blob_exists(api, digest):
            if path not in done:
                done[path] = digest
                save_done()
            log(f"SKIP already-present {path}")
            continue
        if not stream_shard(args.repo, path, digest, s["size"], api, workdir, cfg, args.retries, log):
            log(f"ABORT on {path}")
            return 1
        done[path] = digest
        save_done()

    for s in small:
        path = s["rfilename"]
        local = workdir / "small" / path
        url = f"https://huggingface.co/{args.repo}/resolve/main/{urllib.parse.quote(path)}"
        if not local.exists() or local.stat().st_size != s["size"]:
            download_small(url, local, cfg)
        if local.stat().st_size != s["size"]:
            raise SystemExit(f"{path}: size mismatch after download")
        sha = sha256_file(local)
        expected = (s.get("lfs") or {}).get("sha256")
        if expected and sha != expected:
            raise SystemExit(f"{path}: sha256 mismatch ({sha} != {expected})")
        digest = "sha256:" + sha
        if blob_exists(api, digest):
            if path not in done:
                done[path] = digest
                save_done()
            log(f"SKIP already-present {path}")
            continue
        upload_local(local, digest, api, workdir)
        log(f"OK {path} ({s['size']} bytes)")
        done[path] = digest
        save_done()

    files_map = {
        s["rfilename"]: done[s["rfilename"]]
        for s in sorted(shards + small, key=lambda x: x["rfilename"])
    }
    (workdir / "files.json").write_text(json.dumps(files_map, indent=1))
    log(f"files.json: {len(files_map)} files")

    if args.base_tag:
        request = build_create_request(api, args.model, args.base_tag, args.quantize, files_map, args.license_file)
    else:
        request = {"model": args.model, "files": files_map, "quantize": args.quantize, "stream": True}
    req_path = workdir / "create_request.json"
    req_path.write_text(json.dumps(request))
    log(f"create_request.json written ({req_path})")
    log(
        "create with: curl -sS -X POST "
        f"{api}/api/create -H 'Content-Type: application/json' --data-binary @{req_path}"
    )

    if args.create:
        log("running /api/create")
        run_create(api, request)
        log("create finished")

    log(f"ALL DONE in {(time.time() - t_all) / 60:.1f} min")
    return 0


if __name__ == "__main__":
    sys.exit(main())
