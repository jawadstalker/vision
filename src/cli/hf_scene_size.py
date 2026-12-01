"""Show file sizes inside a Hugging Face dataset repo WITHOUT downloading anything.

    python -m src.cli.hf_scene_size                           # top level of the repo (not recursive)
    python -m src.cli.hf_scene_size --path scene_28_1         # sizes of everything under a path

Needs a Hugging Face login with access to the dataset (accept its license on the website,
then `hf auth login`), or a token in the HF_TOKEN environment variable.
"""
from __future__ import annotations

import argparse


def human(n: float) -> str:
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if abs(n) < 1000 or unit == "TB":
            return f"{n:.0f} {unit}" if unit == "B" else f"{n:.2f} {unit}"
        n /= 1000.0
    return f"{n:.2f} TB"


def summarize(entries, base: str = "", top: int = 15) -> dict:
    """entries: objects with .path and (for files) .size. Folders have no size and are skipped."""
    prefix = base.strip("/")
    groups: dict[str, int] = {}
    files: list[tuple[int, str]] = []
    for e in entries:
        size = getattr(e, "size", None)
        if size is None:
            continue
        rel = e.path[len(prefix):].lstrip("/") if prefix and e.path.startswith(prefix) else e.path
        key = rel.split("/")[0] if "/" in rel else "(files directly here)"
        groups[key] = groups.get(key, 0) + int(size)
        files.append((int(size), e.path))
    files.sort(reverse=True)
    return {"total": sum(groups.values()), "n_files": len(files), "groups": groups,
            "largest": files[:top]}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", default="Torc-Robotics/TruckDrive")
    ap.add_argument("--path", default="", help="folder inside the repo, e.g. scene_28_1")
    ap.add_argument("--top", type=int, default=15, help="how many largest files to list")
    ap.add_argument("--token", default=None, help="HF token (default: saved login or HF_TOKEN)")
    a = ap.parse_args()

    from huggingface_hub import HfApi

    api = HfApi(token=a.token)
    recursive = bool(a.path)          # never recurse over the whole 28.8 TB repository
    try:
        entries = list(api.list_repo_tree(a.repo, path_in_repo=a.path or None,
                                          recursive=recursive, repo_type="dataset"))
    except Exception as e:  # noqa: BLE001
        raise SystemExit(
            f"Could not list '{a.repo}' (path='{a.path}'): {e}\n"
            "Check: 1) you accepted the dataset license on the website with this account, "
            "2) you are logged in (hf auth login), 3) the path exists (run without --path first).")

    if not recursive:
        print(f"Top level of {a.repo}:")
        for e in entries[:100]:
            size = getattr(e, "size", None)
            print(f"  {e.path}  " + ("[folder]" if size is None else human(size)))
        if len(entries) > 100:
            print(f"  ... {len(entries) - 100} more entries")
        print("\nNow run again with --path <folder> to see sizes under it.")
        return

    s = summarize(entries, a.path, a.top)
    if s["n_files"] == 0:
        raise SystemExit(f"No files found under '{a.path}'. Run without --path to see the layout.")
    print(f"{a.path}: {s['n_files']} files, total {human(s['total'])}\n")
    print("by sub-folder / group:")
    for k, v in sorted(s["groups"].items(), key=lambda kv: -kv[1]):
        print(f"  {k:<40} {human(v):>12}")
    print(f"\nlargest {len(s['largest'])} files:")
    for size, path in s["largest"]:
        print(f"  {human(size):>12}  {path}")


if __name__ == "__main__":
    main()
