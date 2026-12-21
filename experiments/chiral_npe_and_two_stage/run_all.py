"""One-Command End-to-End Orchestrator for Two-Stage Permutation-Invariant SAFE Experiment.

Modes:
- `smoke`  : 2,000 molecules, 2 epochs, `small` preset (< 1 min, verifies server GPU & dependencies)
- `medium` : 100,000 molecules, 15 epochs, `base` preset (~25-40 min on 1 GPU)
- `full`   : Full 894,326 dataset (`max_molecules=0`), 20/25 epochs, `base` preset (full server benchmark)
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent

MODE_DEFAULTS = {
    "smoke": {
        "max_molecules": 2000,
        "preset": "small",
        "m2_epochs": 2,
        "m1_epochs": 2,
        "batch_size": 64,
        "eval_test": 100,
        "num_gen": 50,
        "num_inpaint": 30,
    },
    "medium": {
        "max_molecules": 100000,
        "preset": "base",
        "m2_epochs": 15,
        "m1_epochs": 20,
        "batch_size": 256,
        "eval_test": 1000,
        "num_gen": 1000,
        "num_inpaint": 300,
    },
    "full": {
        "max_molecules": 0,
        "preset": "base",
        "m2_epochs": 20,
        "m1_epochs": 25,
        "batch_size": 256,
        "eval_test": 2000,
        "num_gen": 1000,
        "num_inpaint": 500,
    },
}


def run_cmd(cmd: list[str]):
    print("\n" + "=" * 76, flush=True)
    print("RUNNING:", " ".join(str(c) for c in cmd), flush=True)
    print("=" * 76, flush=True)
    subprocess.run([str(c) for c in cmd], check=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data-path", type=Path, default=None, help="Path to sources.jsonl.gz / .csv / .smi (not required when --only-step3 or --skip-step1)")
    ap.add_argument("--work-dir", type=Path, default=Path("outputs/run_full"))
    ap.add_argument("--mode", choices=list(MODE_DEFAULTS.keys()), default="full")
    ap.add_argument("--preset", choices=["small", "base", "large"], default=None)
    ap.add_argument("--vocab-budget", type=int, default=3000)
    ap.add_argument("--cpu-workers", type=int, default=max(1, min(24, (os.cpu_count() or 8))))
    ap.add_argument("--device", type=str, default="auto")
    ap.add_argument("--skip-step1", action="store_true", help="Reuse already prepared encoded_*.pkl in work-dir")
    ap.add_argument("--only-step3", action="store_true", help="Reuse Step 1 encoded_*.pkl AND Step 2 model2_best.pt; only train Model 1 & evaluate")
    args = ap.parse_args()

    mcfg = dict(MODE_DEFAULTS[args.mode])
    if args.preset is not None:
        mcfg["preset"] = args.preset

    args.work_dir.mkdir(parents=True, exist_ok=True)
    py = sys.executable
    t_start = time.time()

    if not args.skip_step1 and not args.only_step3:
        if args.data_path is None:
            ap.error("--data-path is required unless --skip-step1 or --only-step3 is set")
        run_cmd([
            py, HERE / "step1_prepare_data.py",
            "--data-path", args.data_path,
            "--work-dir", args.work_dir,
            "--vocab-budget", str(args.vocab_budget),
            "--max-molecules", str(mcfg["max_molecules"]),
            "--workers", str(args.cpu_workers),
        ])

    if not args.only_step3:
        run_cmd([
            py, HERE / "step2_train_assembler.py",
            "--work-dir", args.work_dir,
            "--preset", mcfg["preset"],
            "--epochs", str(mcfg["m2_epochs"]),
            "--batch-size", str(mcfg["batch_size"]),
            "--device", args.device,
            "--eval-test-samples", str(mcfg["eval_test"]),
        ])

    run_cmd([
        py, HERE / "step3_train_diffusion_and_eval.py",
        "--work-dir", args.work_dir,
        "--preset", mcfg["preset"],
        "--epochs", str(mcfg["m1_epochs"]),
        "--batch-size", str(mcfg["batch_size"]),
        "--device", args.device,
        "--num-gen", str(mcfg["num_gen"]),
        "--num-inpaint", str(mcfg["num_inpaint"]),
    ])

    # Consolidate master summary JSON
    master = {
        "mode": args.mode,
        "preset": mcfg["preset"],
        "total_wall_seconds": round(time.time() - t_start, 2),
        "step1_codec": json.loads((args.work_dir / "step1_codec_report.json").read_text(encoding="utf-8")),
        "step2_assembler": json.loads((args.work_dir / "step2_assembler_report.json").read_text(encoding="utf-8")),
        "step3_end_to_end": json.loads((args.work_dir / "step3_e2e_report.json").read_text(encoding="utf-8")),
    }
    out_master = args.work_dir / "master_summary.json"
    out_master.write_text(json.dumps(master, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nAll 3 stages finished in {master['total_wall_seconds']:.1f}s -> {out_master}", flush=True)


if __name__ == "__main__":
    main()
