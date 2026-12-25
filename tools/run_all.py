"""Recompute every result, in the right order, once the model is trained and the frames are labelled.

    python -m tools.run_all

Each step is a separate program that can also be run alone. The first failure stops the run.
"""
from __future__ import annotations

import subprocess
import sys

STEPS = [["tools.eval_validation"], ["tools.export_model"], ["tools.eval_hand_labels"], ["tools.count_alerts"],
         ["tools.bench_speed"], ["tools.drop_test"], ["tools.mutation_check"], ["tools.update_readme"]]


def main() -> None:
    for step in STEPS:
        print("==", *step, flush=True)
        if subprocess.run([sys.executable, "-m", *step]).returncode:
            raise SystemExit(f"stopped at {step[0]}")


if __name__ == "__main__":
    main()
