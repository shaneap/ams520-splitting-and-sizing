"""Reproduce every table and figure in the project, in order.

    python run_all.py              # all three phases (about 3 to 5 minutes)
    python run_all.py --phase 3    # one phase (phase 3 needs phase 2's outputs)

Results are written to results/phase1, results/phase2 and results/phase3.
"""
import argparse, os, subprocess, sys, time

ROOT = os.path.dirname(os.path.abspath(__file__))
ap = argparse.ArgumentParser()
ap.add_argument("--phase", type=int, choices=[1, 2, 3])
phases = [ap.parse_args().phase] if ap.parse_args().phase else [1, 2, 3]

t0 = time.time()
for p in phases:
    print(f"\n{'=' * 70}\nPhase {p}\n{'=' * 70}", flush=True)
    t = time.time()
    subprocess.run([sys.executable, os.path.join(ROOT, "src", f"phase{p}.py")], cwd=ROOT, check=True)
    print(f"Phase {p} finished in {time.time() - t:.0f}s", flush=True)
print(f"\nAll done in {(time.time() - t0) / 60:.1f} min. See results/phase*/summary*.txt")
