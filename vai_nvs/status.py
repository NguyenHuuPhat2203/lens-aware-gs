"""Lightweight live status beacon to Hugging Face (`status` branch) when running on Kaggle.

No-op locally (only fires when KAGGLE_KERNEL_RUN_TYPE and HF_TOKEN are set). All errors are swallowed
so telemetry can never interrupt a training run.
"""

from __future__ import annotations

import json
import os
import time
from datetime import datetime, timezone

HF_REPO = os.environ.get("HF_REPO", "LuxeFats/Splatting")
STATUS_BRANCH = "status"


def report(stage: str, **info) -> None:
    run_type = os.environ.get("KAGGLE_KERNEL_RUN_TYPE") or ("Colab" if os.environ.get("COLAB_RELEASE_TAG") else None)
    if not run_type or not os.environ.get("HF_TOKEN"):
        return
    try:
        from huggingface_hub import HfApi

        gpu = os.environ.get("CUDA_VISIBLE_DEVICES", "main").replace(",", "_")
        payload = {
            "ts": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "run_type": run_type,
            "gpu": gpu,
            "stage": stage,
            **info,
        }
        api = HfApi()
        api.create_branch(HF_REPO, repo_type="dataset", branch=STATUS_BRANCH, exist_ok=True)
        for _ in range(2):
            try:
                api.upload_file(
                    path_or_fileobj=json.dumps(payload, indent=2).encode("utf-8"),
                    path_in_repo=f"status/live_{gpu}.json",
                    repo_id=HF_REPO,
                    repo_type="dataset",
                    revision=STATUS_BRANCH,
                    commit_message=f"status: {stage} ({gpu})",
                )
                return
            except Exception:
                time.sleep(1.0)
    except Exception:
        pass
