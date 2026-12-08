"""CPU-only self-checks: `python -m vai_nvs.selfcheck` (no GPU, COLMAP or data needed)."""

from vai_nvs import cameras, depth_prior, metrics, pipeline, preprocess_colmap, status, submission, test_poses, train

if __name__ == "__main__":
    for module in (test_poses, cameras, preprocess_colmap, metrics, submission, train, depth_prior, pipeline):
        module.demo()
    print("all self-checks OK")
    status.report("selfcheck_ok")
