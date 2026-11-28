"""Run the whole closed loop end to end on CPU.

    python run_all.py              # full profile (reported results), ~22 min on a 2-core CPU
    IRLOOP_QUICK=1 python run_all.py   # smoke test, ~11 min, writes to results_quick/
    python run_all.py --from e04   # resume from a stage (earlier outputs must exist)
"""
import json
import os
import subprocess
import sys
import time

ROOT = os.path.dirname(os.path.abspath(__file__))
STAGES = ["e01_train_testbed", "e02_grounding_sweep", "e03_latent_discovery", "e04_recovery",
          "e05_freeze_and_localize", "e06_repair", "e07_audit", "e08_figures", "e09_report"]


def main():
    start = 0
    if "--from" in sys.argv:
        key = sys.argv[sys.argv.index("--from") + 1]
        start = next(i for i, s in enumerate(STAGES) if s.startswith(key))
    sys.path.insert(0, ROOT)
    from irloop.config import get_config
    cfg = get_config()
    os.makedirs(cfg.results, exist_ok=True)
    timings = {}
    t_all = time.time()
    for s in STAGES[start:]:
        t0 = time.time()
        print(f"\n=== {s} ===", flush=True)
        r = subprocess.run([sys.executable, os.path.join(ROOT, "experiments", f"{s}.py")],
                           cwd=os.path.join(ROOT, "experiments"))
        timings[s] = round(time.time() - t0, 1)
        if r.returncode != 0:
            print(f"stage {s} failed (exit {r.returncode})")
            sys.exit(r.returncode)
    timings["total"] = round(time.time() - t_all, 1)
    import platform
    import torch
    info = {"timings_seconds": timings, "python": platform.python_version(), "torch": torch.__version__,
            "cpu_threads": torch.get_num_threads(), "platform": platform.platform(), "profile": cfg.profile}
    json.dump(info, open(os.path.join(cfg.results, "run_info.json"), "w"), indent=1)
    print(f"\nDone in {timings['total'] / 60:.1f} min. Results in {cfg.results}")


if __name__ == "__main__":
    main()
