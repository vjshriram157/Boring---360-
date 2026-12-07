"""Run right after `modal deploy modal_app.py` (or modal_app_staging.py):

    python scripts/warm_gpu.py boring360            # prod
    python scripts/warm_gpu.py boring360-v2-test    # staging

The first GpuWorker start of a new deploy builds its memory snapshot, which took 67-110 s on
2026-12-07 and was billed to the first user's scan (1.92 INR instead of ~0.7). One call here
builds it at deploy time instead. Measured on staging after a deploy: 16 s, then 91 s (snapshot
built on that second start), then 15, 13, 7 s. So it starts the worker twice, letting it scale
down (15 s window) in between.
"""
import sys
import time

import modal

app_name = sys.argv[1] if len(sys.argv) > 1 else "boring360"
worker = modal.Cls.from_name(app_name, "GpuWorker")()
for n in range(2):
    if n:
        time.sleep(25)
    t = time.perf_counter()
    print(f"start {n + 1}:", worker.warm.remote(), f"{time.perf_counter() - t:.1f} s", flush=True)
