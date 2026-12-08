"""Sync code / data / outputs with one private Hugging Face dataset repo. No CLI, no temp extraction.

Config in <repo>/.env (see .env.example):   HF_TOKEN=hf_...   HF_REPO=<user>/var-nvs

    python scripts/hf_sync.py code            # upload vai_nvs/ (after every code change)
    python scripts/hf_sync.py data            # stream phase1/ out of VAI_NVS_DATA.zip, one commit per scene
    python scripts/hf_sync.py pull outputs    # fetch outputs/ (models, renders, submission.zip)

Repo layout:  vai_nvs/   phase1/<split>/<scene>/...   outputs/<run>/{models,renders,submission.zip}
Re-running `data` is cheap: scenes already in the repo are skipped.
"""

from __future__ import annotations

import argparse
import os
import zipfile
from itertools import groupby
from pathlib import Path

from huggingface_hub import CommitOperationAdd, HfApi

ROOT = Path(__file__).resolve().parents[1]


def load_env(path: Path = ROOT / ".env") -> dict[str, str]:
    env = dict(os.environ)
    if path.is_file():
        for line in path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if line and not line.startswith("#") and "=" in line:
                k, v = line.split("=", 1)
                env.setdefault(k.strip(), v.strip().strip("'\""))
    missing = [k for k in ("HF_TOKEN", "HF_REPO") if k not in env]
    if missing:
        raise SystemExit(f"Missing {missing}: put them in {path} (see .env.example)")
    return env


CODE_PATTERNS = ["vai_nvs/*.py", "scripts/prepare_dl3dv.py", "requirements.txt"]


def push_code(api: HfApi, repo: str) -> None:
    api.upload_folder(
        repo_id=repo, repo_type="dataset", folder_path=ROOT, allow_patterns=CODE_PATTERNS,
        delete_patterns=CODE_PATTERNS, commit_message="update code",
    )


def scene_of(member: str) -> str:
    return "/".join(member.split("/")[:3])  # phase1/<split>/<scene>


def push_data(api: HfApi, repo: str, data_zip: Path) -> None:
    """One commit per scene, file bytes streamed from the zip; nothing written to disk."""
    existing = {scene_of(f) for f in api.list_repo_files(repo, repo_type="dataset") if f.startswith("phase1/")}
    with zipfile.ZipFile(data_zip) as zf:
        members = sorted(
            m for m in zf.namelist()
            if m.startswith("phase1/") and "__MACOSX" not in m and not m.endswith(("/", ".DS_Store"))
        )
        for scene, files in groupby(members, key=scene_of):
            if scene in existing:
                print("skip (already uploaded):", scene)
                continue
            files = list(files)
            ops = [CommitOperationAdd(path_in_repo=f, path_or_fileobj=zf.read(f)) for f in files]
            api.create_commit(repo_id=repo, repo_type="dataset", operations=ops, commit_message=f"data: {scene}")
            print(f"uploaded {scene}: {len(files)} files")


def pull(api: HfApi, repo: str, pattern: str, dest: Path) -> None:
    api.snapshot_download(repo_id=repo, repo_type="dataset", local_dir=dest, allow_patterns=[f"{pattern}/*"])


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("what", choices=["code", "data", "pull"])
    p.add_argument("pattern", nargs="?", default="outputs", help="for pull: top-level folder to fetch")
    p.add_argument("--data_zip", type=Path, default=ROOT / "VAI_NVS_DATA.zip")
    p.add_argument("--dest", type=Path, default=ROOT)
    args = p.parse_args()

    env = load_env()
    api = HfApi(token=env["HF_TOKEN"])
    repo = env["HF_REPO"]
    api.create_repo(repo, repo_type="dataset", private=True, exist_ok=True)
    {"code": lambda: push_code(api, repo),
     "data": lambda: push_data(api, repo, args.data_zip),
     "pull": lambda: pull(api, repo, args.pattern, args.dest)}[args.what]()
    print("done:", args.what, repo)


if __name__ == "__main__":
    main()
