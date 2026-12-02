"""
Replay an archived staging capture through the current boring360-v2-test pipeline and wait for it.

Usage:
  python scripts/replay_staging_job.py SOURCE_JOB_ID [--seam-cost color|color_grad] [--resolution 2.5k|4k]
Then fetch the result with:  python scripts/pull_staging_job.py OUT_DIR --job NEW_JOB_ID
"""

import argparse
import json
import time
import urllib.request

STAGING_URL = "https://vijay-shriram157--boring360-v2-test-web.us-east.modal.run"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("job_id")
    ap.add_argument("--seam-cost", choices=["color", "color_grad"])
    ap.add_argument("--resolution", choices=["2.5k", "4k"])
    ap.add_argument("--seam-work-width", type=int, help="0 = full canvas resolution")
    ap.add_argument("--blender", choices=["opencv", "enblend"], help="enblend = enblend --fine-mask")
    ap.add_argument("--nona-interp", type=int, choices=[0, 1, 2, 3, 4, 7], help="3 = sinc256 (Lanczos-class)")
    ap.add_argument("--native-4k", action="store_true", help="render 4K natively (no RealESRGAN)")
    args = ap.parse_args()
    body = {k: v for k, v in {"seam_cost": args.seam_cost, "resolution": args.resolution,
                              "blender": args.blender}.items() if v}
    if args.seam_work_width is not None:
        body["seam_work_width"] = args.seam_work_width
    if args.nona_interp is not None:
        body["nona_interp"] = args.nona_interp
    if args.native_4k:
        body["native_4k"] = True
    req = urllib.request.Request(
        f"{STAGING_URL}/replay/{args.job_id}",
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    started = json.loads(urllib.request.urlopen(req, timeout=120).read())
    new_id = started["job_id"]
    print("replay job", new_id, "options", started.get("options"), flush=True)
    while True:
        time.sleep(5)
        st = json.loads(urllib.request.urlopen(f"{STAGING_URL}/status/{new_id}", timeout=60).read())
        if st.get("status") in ("completed", "failed"):
            break
    cost = (st.get("telemetry") or {}).get("cost", {})
    print(json.dumps({"job_id": new_id, "status": st.get("status"), "error": st.get("error"),
                      "total_inr": cost.get("total_inr"), "worst_case_inr": cost.get("worst_case_inr"),
                      "stages_ms": (st.get("telemetry") or {}).get("stages_ms")}, indent=1))


if __name__ == "__main__":
    main()
