"""
Pull the latest (or a given) completed stitch job from the boring360-v2-test staging app:
telemetry/pipeline JSON from the shared modal.Dict job store, and the panorama JPEG from the
staging /outputs endpoint.

Usage:
  python scripts/pull_staging_job.py [OUT_DIR] [--job JOB_ID] [--list N]
"""

import argparse
import json
import time
import urllib.request
from pathlib import Path

import modal

STAGING_URL = "https://vijay-shriram157--boring360-v2-test-web.us-east.modal.run"
JOBS_DICT = "boring360-v2-test-jobs"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("out_dir", nargs="?", default="staging_pulls")
    ap.add_argument("--job", help="specific job id (default: latest completed)")
    ap.add_argument("--list", type=int, default=0, help="list the N most recent jobs and exit")
    args = ap.parse_args()

    jobs = modal.Dict.from_name(JOBS_DICT)
    records = [v for _, v in jobs.items() if isinstance(v, dict)]
    records.sort(key=lambda r: float(r.get("updated_at") or r.get("created_at") or 0), reverse=True)

    if args.list:
        for r in records[: args.list]:
            ts = time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(float(r.get("created_at") or 0)))
            print(f"{r.get('job_id')}  {ts}  {r.get('status'):<10} frames={r.get('frame_count')}  "
                  f"{r.get('width')}x{r.get('height')}")
        return

    if args.job:
        job = next((r for r in records if r.get("job_id") == args.job), None)
    else:
        job = next((r for r in records if r.get("status") == "completed"), None)
    if job is None:
        raise SystemExit("No matching job found in the staging job store (jobs expire after ~1h).")

    out = Path(args.out_dir) / job["job_id"]
    out.mkdir(parents=True, exist_ok=True)
    (out / "job.json").write_text(json.dumps(job, indent=1, default=str), encoding="utf-8")
    if job.get("status") == "completed" and job.get("filename"):
        data = urllib.request.urlopen(f"{STAGING_URL}/outputs/{job['filename']}", timeout=120).read()
        (out / job["filename"]).write_bytes(data)
    print(json.dumps({k: job.get(k) for k in ("job_id", "status", "error", "frame_count", "width", "height",
                                              "is_full_360", "telemetry", "ai_healing")}, indent=1, default=str))
    print("saved to", out.resolve())


if __name__ == "__main__":
    main()
