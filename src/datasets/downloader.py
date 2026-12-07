"""Resumable download of TruckDrive scene archives (plain HTTP Range requests).

Why: with recent huggingface_hub versions an interrupted download of a multi-GB file restarts from zero.
Here the partial data is kept in `<file>.zip.part`, and every retry / every new run continues with a
`Range: bytes=<size>-` request. Completed archives are extracted exactly like the official script does
(`<scene>/camera.zip` -> `<scene>/camera/`) so the rest of the project does not notice the difference.

Not verified against the real Hugging Face servers from the development sandbox (the repository is
gated). If a log line says "server ignored the Range header", resuming is not supported there.
"""
from __future__ import annotations

import re
import shutil
import time
import zipfile
from pathlib import Path
from typing import Callable
from urllib.parse import quote

import requests

ENDPOINT = "https://huggingface.co"
ARCHIVES = ("camera", "calibrations", "annotations", "poses")


def resolve_url(endpoint: str, repo_id: str, path: str) -> str:
    return f"{endpoint.rstrip('/')}/datasets/{repo_id}/resolve/main/{quote(path)}"


def _total_from(resp: requests.Response, have: int) -> int | None:
    cr = resp.headers.get("Content-Range")
    if cr:
        m = re.search(r"/(\d+)$", cr)
        if m:
            return int(m.group(1))
    cl = resp.headers.get("Content-Length")
    if cl and cl.isdigit():
        return have + int(cl) if resp.status_code == 206 else int(cl)
    return None


def download_resumable(url: str, dest: Path, headers: dict | None = None, retries: int = 100,
                       chunk: int = 1 << 20, backoff: float = 2.0, session: requests.Session | None = None,
                       log: Callable[[str], None] = print) -> Path:
    """Download `url` to `dest`, resuming from `dest.part`. Returns dest. Raises RuntimeError when the
    file is still incomplete after `retries` attempts."""
    dest = Path(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_name(dest.name + ".part")
    sess = session or requests.Session()
    total: int | None = None
    last_log = 0.0

    for attempt in range(1, retries + 1):
        have = part.stat().st_size if part.exists() else 0
        hdr = dict(headers or {})
        if have:
            hdr["Range"] = f"bytes={have}-"
        try:
            with sess.get(url, headers=hdr, stream=True, timeout=(30, 60), allow_redirects=True) as r:
                if r.status_code == 416:                         # nothing left to fetch
                    total = have if total is None else total
                    break
                r.raise_for_status()
                if have and r.status_code == 200:                # server ignored Range: start over
                    log("  server ignored the Range header: restarting this file from the beginning")
                    have = 0
                total = _total_from(r, have) or total
                with open(part, "ab" if have else "wb") as f:
                    for block in r.iter_content(chunk):
                        f.write(block)
                        now = time.time()
                        if now - last_log > 10:
                            last_log = now
                            size = part.stat().st_size
                            if total:
                                log(f"  {dest.name}: {size / 1e6:,.0f} / {total / 1e6:,.0f} MB "
                                    f"({100 * size / total:.0f} %)")
        except (requests.RequestException, OSError) as e:
            log(f"  attempt {attempt}: {type(e).__name__}: {str(e)[:120]} -> retrying (the partial file is kept)")
            time.sleep(min(backoff * attempt, 30.0) if backoff else 0)
            continue
        if total is None or part.stat().st_size >= total:
            break
        log(f"  attempt {attempt}: connection ended early, resuming")
    size = part.stat().st_size if part.exists() else 0
    if total is not None and size != total:
        raise RuntimeError(f"{dest.name}: incomplete ({size} of {total} bytes) after {retries} attempts; "
                           "run the same command again to continue")
    part.replace(dest)
    return dest


def extract_archive(zip_path: Path, target_dir: Path) -> None:
    """Extract into a temporary folder, then rename (a crash never leaves a half-extracted folder)."""
    tmp = target_dir.with_name(target_dir.name + ".extracting")
    shutil.rmtree(tmp, ignore_errors=True)
    with zipfile.ZipFile(zip_path) as z:
        z.extractall(tmp)
    shutil.rmtree(target_dir, ignore_errors=True)
    tmp.rename(target_dir)


def fetch_scene(scene: str, out_dir: Path, repo_id: str = "Torc-Robotics/TruckDrive",
                archives: tuple[str, ...] = ARCHIVES, token: str | None = None, endpoint: str = ENDPOINT,
                keep_zips: bool = False, retries: int = 100, backoff: float = 2.0,
                log: Callable[[str], None] = print) -> list[str]:
    """Download + extract the requested archives of one scene. Returns the names that were done."""
    scene_dir = Path(out_dir) / "TruckDrive" / scene
    headers = {"Authorization": f"Bearer {token}"} if token else {}
    done = []
    for name in archives:
        target = scene_dir / name
        if target.is_dir() and any(target.iterdir()):
            log(f"{scene}/{name}: already extracted, skipping")
            continue
        zip_path = scene_dir / f"{name}.zip"
        url = resolve_url(endpoint, repo_id, f"TruckDrive/{scene}/{name}.zip")
        log(f"{scene}/{name}: downloading")
        download_resumable(url, zip_path, headers, retries=retries, backoff=backoff, log=log)
        log(f"{scene}/{name}: extracting")
        try:
            extract_archive(zip_path, target)
        except zipfile.BadZipFile:
            zip_path.unlink(missing_ok=True)
            raise RuntimeError(f"{zip_path.name} is corrupt and was deleted; run the command again")
        if not keep_zips:
            zip_path.unlink(missing_ok=True)
        done.append(name)
    return done
