"""
Complementarity of sparse and neural formula rankings.

Each sparse run is fused with a neural run (RRF, k = 60, as in src.eval.fuse). The table shows
how the sparse run does alone and fused, and how much the two rankings overlap:

  alone, fused   nDCG′ of the sparse run alone and of its fusion with the neural run
                 (fused MAP′ and P′@10 too)
  Δ neural       fused − neural run alone (nDCG′), paired randomisation p
  Δ base         fused − fusion of the first sparse run given (the baseline), p
  ρ              Spearman correlation of per-topic nDCG′, sparse alone vs neural alone
                 (low: they succeed on different topics)
  overlap@k      Jaccard overlap of the relevant formulas (grade ≥ 2) each run has in its top k,
                 averaged over topics where either has one
  only@k         relevant formulas per topic in the sparse top k but not in the neural top k

Usage:
    python -m src.eval.complementarity --split dev --neural runs/gnn_best_ft_pa05_dev.tsv \\
        runs/bm25_dev.tsv runs/bm25_*_dev.tsv runs/tfidf_*_dev.tsv
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import numpy as np
from scipy.stats import spearmanr

from src.data.paths import resolve_year
from src.data.qrels import Qrels, load_qrels, relevant
from src.eval.compare import paired_randomization
from src.eval.fuse import fuse_rrf
from src.eval.metrics import EvalResult, Run, evaluate, ranked
from src.eval.runs import read_run


def per_topic(result: EvalResult, topics: Sequence[str], measure: str = "ndcg") -> np.ndarray:
    return np.array([result.per_topic[t][measure] for t in topics])


def overlap(a: Run, b: Run, qrels: Qrels, k: int) -> Tuple[float, float]:
    """(mean Jaccard of the relevant formulas in each top k, mean relevant per topic only in a's top k)."""
    jaccards: List[float] = []
    only: List[int] = []
    for t in qrels:
        rel = relevant(qrels, t)
        in_a = {d for d in ranked(a.get(t, {}))[:k] if d in rel}
        in_b = {d for d in ranked(b.get(t, {}))[:k] if d in rel}
        if in_a | in_b:
            jaccards.append(len(in_a & in_b) / len(in_a | in_b))
        only.append(len(in_a - in_b))
    return (float(np.mean(jaccards)) if jaccards else 0.0), float(np.mean(only))


def analyse(sparse_paths: Sequence[Path], neural_path: Path, split: str, k: int) -> Tuple[EvalResult, List[Dict]]:
    qrels = load_qrels(resolve_year(split))
    topics = sorted(qrels)
    neural = read_run(neural_path)[0]
    neural_eval = evaluate(neural, qrels)
    neural_ndcg = per_topic(neural_eval, topics)

    rows: List[Dict] = []
    base_fused = None
    for path in sparse_paths:
        sparse = read_run(path)[0]
        alone_eval = evaluate(sparse, qrels)
        fused_eval = evaluate(fuse_rrf([sparse, neural]), qrels)
        fused_ndcg = per_topic(fused_eval, topics)
        if base_fused is None:
            base_fused = fused_ndcg
        jaccard, only = overlap(sparse, neural, qrels, k)
        rows.append({
            "run": path.stem.replace(f"_{split}", ""),
            "alone": alone_eval.mean["ndcg"],
            "fused": fused_eval.mean["ndcg"],
            "fused_map": fused_eval.mean["map"],
            "fused_p10": fused_eval.mean["P_10"],
            "d_neural": float((fused_ndcg - neural_ndcg).mean()),
            "p_neural": paired_randomization(fused_ndcg - neural_ndcg),
            "d_base": float((fused_ndcg - base_fused).mean()),
            "p_base": paired_randomization(fused_ndcg - base_fused),
            "rho": float(spearmanr(per_topic(alone_eval, topics), neural_ndcg).correlation),
            "overlap": jaccard,
            "only": only,
        })
    return neural_eval, rows


def _p(p: float) -> str:
    return f"{p:.3f}{' *' if p < 0.05 else ''}"


def markdown(neural_name: str, neural_eval: EvalResult, rows: List[Dict], k: int) -> str:
    m = neural_eval.mean
    lines = [f"Neural run {neural_name} alone: nDCG′ {m['ndcg']:.4f}  MAP′ {m['map']:.4f}  P′@10 {m['P_10']:.4f}",
             "",
             f"| Sparse run | Alone nDCG′ | Fused nDCG′ | Fused MAP′ | Fused P′@10 | Δ neural (p) | Δ base (p) "
             f"| ρ | overlap@{k} | only@{k} |",
             "|---|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        lines.append(f"| {r['run']} | {r['alone']:.4f} | {r['fused']:.4f} | {r['fused_map']:.4f} | {r['fused_p10']:.4f} "
                     f"| {r['d_neural']:+.4f} ({_p(r['p_neural'])}) | {r['d_base']:+.4f} ({_p(r['p_base'])}) "
                     f"| {r['rho']:.2f} | {r['overlap']:.3f} | {r['only']:.2f} |")
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("runs", nargs="+", type=Path, help="sparse runs; the first is the baseline for Δ base")
    parser.add_argument("--neural", required=True, type=Path, help="neural run to fuse each sparse run with")
    parser.add_argument("--split", required=True, help="split whose qrels are used (train/dev/test)")
    parser.add_argument("--k", type=int, default=100, help="depth for the overlap diagnostics")
    parser.add_argument("--csv", type=Path, help="also write the rows as CSV (for figures)")
    args = parser.parse_args()

    neural_eval, rows = analyse(args.runs, args.neural, args.split, args.k)
    print(markdown(args.neural.stem, neural_eval, rows, args.k))
    if args.csv:
        args.csv.parent.mkdir(parents=True, exist_ok=True)
        with args.csv.open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)


if __name__ == "__main__":
    main()