"""Run the fragment-conditioning comparison: enriched vs random vs none.

Conditions are given as a JSON file: [{"name": "...", "tokens": [id,...] | null}, ...]
Each condition x each seed runs guided.py with an identical budget; results are
aggregated into mean+-std of best score / top-10 mean and an AUC-over-budget metric.

Usage: python run_compare.py --conditions conds_qed.json --oracle qed --seeds 1,2,3
"""
import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
RESULTS = HERE / "results"


def auc_best(history, budget_per_iter):
    """Normalized area under the best-so-far curve (0..1 relative to final best)."""
    best, area = 0.0, 0.0
    for i, h in enumerate(history):
        best = max(best, h["best"])
        area += best
    final = max(best, 1e-9)
    return area / (len(history) * final)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--conditions", required=True)
    ap.add_argument("--oracle", default="qed")
    ap.add_argument("--seeds", default="1,2,3")
    ap.add_argument("--pop", type=int, default=256)
    ap.add_argument("--iters", type=int, default=10)
    ap.add_argument("--run", default="run2")
    args = ap.parse_args()

    conds = json.loads(Path(args.conditions).read_text())
    seeds = [int(s) for s in args.seeds.split(",")]
    agg = {}
    for c in conds:
        name = c["name"]
        agg[name] = []
        for seed in seeds:
            cmd = [sys.executable, "guided.py", "--run", args.run,
                   "--oracle", args.oracle, "--pop", str(args.pop),
                   "--iters", str(args.iters), "--seed", str(seed), "--workers", "64"]
            if c.get("tokens"):
                cmd += ["--tokens", ",".join(map(str, c["tokens"]))]
            else:
                cmd += ["--none"]
            t0 = time.time()
            r = subprocess.run(cmd, capture_output=True, text=True)
            if r.returncode != 0:
                print(f"[FAIL] {name} seed {seed}\n{r.stderr[-800:]}", flush=True)
                continue
            tag = "none" if not c.get("tokens") else "-".join(map(str, c["tokens"]))
            dst = RESULTS / f"guided_{args.oracle}_{tag}.json"
            res = json.loads(dst.read_text())
            res["auc"] = auc_best(res["history"], args.pop)
            res["seed"] = seed
            res["condition"] = name
            res["seconds"] = round(time.time() - t0, 1)
            agg[name].append(res)
            print(f"[ok] {name} seed {seed}: best {res['best_score']:.4f} "
                  f"top10 {res['top10_mean']:.4f} auc {res['auc']:.3f}", flush=True)

    summary = {}
    for name, runs in agg.items():
        if not runs:
            continue
        for k in ("best_score", "top10_mean", "auc"):
            vs = [r[k] for r in runs]
            mu = sum(vs) / len(vs)
            sd = (sum((v - mu) ** 2 for v in vs) / len(vs)) ** 0.5
            summary.setdefault(k, {})[name] = [round(mu, 4), round(sd, 4)]
        summary.setdefault("runs", {})[name] = [
            {kk: r[kk] for kk in ("seed", "best_score", "top10_mean", "auc")} for r in runs]
    out = HERE / "data" / f"compare_{args.oracle}.json"
    out.write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
