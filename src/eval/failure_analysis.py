"""
Per-topic failure analysis: on which queries one run beats another, and why.

Each topic's query formula is described by properties computed from its official SLT/OPT:
  size        nodes in its SLT (symbols and structures as written)
  variables   distinct variable symbols (single Latin or Greek letters, as in src.pretrain.augment)
  depth       depth of its OPT (how deeply operators nest)
  relevant    relevant formulas in the qrels (grade ≥ 2): how many good answers exist
Topics are split into thirds by each property (topics whose tree could not be parsed form an "n/a"
group). For each group the table gives both runs' mean nDCG′ and P′@10, the mean difference with a
paired randomisation p-value, and wins/losses. Spearman's ρ between the property and the per-topic
nDCG′ difference summarises the trend. The topics with the largest differences either way are listed
with their LaTeX, as examples.

Usage:
    python -m src.eval.failure_analysis --split test runs/bm25_tree_pairs_unified_test.tsv runs/gnn_ft_final_test.tsv
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import numpy as np
from scipy.stats import spearmanr

from src.data.formula_graph import FormulaGraph, opt_graph, slt_graph
from src.data.paths import resolve_year
from src.data.qrels import load_qrels, relevant
from src.data.topics import Topic, load_topics
from src.eval.compare import paired_randomization
from src.eval.metrics import evaluate
from src.eval.runs import read_run
from src.pretrain.augment import variable_class

PROPERTIES = {
    "size": "SLT nodes in the query formula",
    "variables": "distinct variables in the query formula",
    "depth": "operator nesting depth (OPT)",
    "relevant": "relevant formulas in the qrels",
}


def tree_depth(g: FormulaGraph) -> int:
    """Longest root-to-leaf path, in edges."""
    children: Dict[int, List[int]] = {}
    has_parent = set()
    for a, b, _ in g.edges:
        children.setdefault(a, []).append(b)
        has_parent.add(b)
    stack = [(n, 0) for n in range(g.num_nodes) if n not in has_parent]
    depth = 0
    while stack:
        node, d = stack.pop()
        depth = max(depth, d)
        stack.extend((c, d + 1) for c in children.get(node, []))
    return depth


def properties(topic: Topic, n_relevant: int) -> Dict[str, Optional[float]]:
    slt, opt = slt_graph(topic.slt), opt_graph(topic.opt)
    return {
        "size": slt.num_nodes if slt else None,
        "variables": len({s for s in slt.symbols if variable_class(s)}) if slt else None,
        "depth": tree_depth(opt) if opt else None,
        "relevant": n_relevant,
    }


def thirds(values: Dict[str, Optional[float]]) -> Dict[str, List[str]]:
    """Topics split at the 1/3 and 2/3 quantiles of a property; unknown values in 'n/a'."""
    known = {t: v for t, v in values.items() if v is not None}
    lo, hi = np.quantile(list(known.values()), [1 / 3, 2 / 3])
    groups = {f"low (≤ {lo:g})": [], f"mid ({lo:g}–{hi:g}]": [], f"high (> {hi:g})": [],
              "n/a": [t for t, v in values.items() if v is None]}
    for t, v in known.items():
        groups[f"low (≤ {lo:g})" if v <= lo else f"mid ({lo:g}–{hi:g}]" if v <= hi else f"high (> {hi:g})"].append(t)
    return {name: ts for name, ts in groups.items() if ts}


def _p(p: float) -> str:
    return f"{p:.3f}{' *' if p < 0.05 else ''}"


def group_row(label: str, topics: Sequence[str], a: Dict[str, Dict[str, float]], b: Dict[str, Dict[str, float]]) -> str:
    cells = [label, str(len(topics))]
    for m in ("ndcg", "P_10"):
        x = np.array([a[t][m] for t in topics])
        y = np.array([b[t][m] for t in topics])
        cells += [f"{x.mean():.3f}", f"{y.mean():.3f}", f"{(x - y).mean():+.3f} ({_p(paired_randomization(x - y))})"]
        if m == "ndcg":
            cells.append(f"{int((x > y).sum())}/{int((x < y).sum())}")
    return "| " + " | ".join(cells) + " |"


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("run_a", type=Path, help="first run (differences are first − second)")
    parser.add_argument("run_b", type=Path, help="second run")
    parser.add_argument("--split", required=True, help="train/dev/test or arqmath1/2/3")
    parser.add_argument("--top", type=int, default=8, help="topics listed for the largest differences each way")
    args = parser.parse_args()

    year = resolve_year(args.split)
    qrels = load_qrels(year)
    topics = load_topics(year)
    ids = sorted(t for t in qrels if t in topics)
    a = evaluate(read_run(args.run_a)[0], qrels).per_topic
    b = evaluate(read_run(args.run_b)[0], qrels).per_topic
    props = {t: properties(topics[t], len(relevant(qrels, t))) for t in ids}
    name_a, name_b = args.run_a.stem, args.run_b.stem
    delta = {t: a[t]["ndcg"] - b[t]["ndcg"] for t in ids}

    header = (f"| Group | Topics | A nDCG′ | B nDCG′ | Δ nDCG′ (p) | A/B wins | A P′@10 | B P′@10 | Δ P′@10 (p) |\n"
              f"|---|---|---|---|---|---|---|---|---|")
    print(f"A = {name_a}, B = {name_b}; {args.split}, {len(ids)} topics\n")
    print(header)
    print(group_row("all", ids, a, b))

    for prop, description in PROPERTIES.items():
        values = {t: props[t][prop] for t in ids}
        known = [t for t in ids if values[t] is not None]
        rho, p = spearmanr([values[t] for t in known], [delta[t] for t in known])
        print(f"\n### {prop}: {description} (Spearman ρ with Δ nDCG′ = {rho:+.2f}, p = {p:.3f}, {len(known)} topics)\n")
        print(header)
        for label, group in thirds(values).items():
            print(group_row(label, group, a, b))

    print(f"\n### Largest differences (Δ nDCG′ = A − B)\n")
    print("| Topic | Δ nDCG′ | A | B | size | vars | depth | relevant | LaTeX |\n|---|---|---|---|---|---|---|---|---|")
    order = sorted(ids, key=lambda t: delta[t], reverse=True)
    for t in order[:args.top] + order[-args.top:]:
        pr = props[t]
        cells = [str(pr[k]) if pr[k] is not None else "—" for k in PROPERTIES]
        latex = topics[t].latex.replace("|", "\\|")
        latex = latex if len(latex) <= 70 else latex[:67] + "..."
        print(f"| {t} | {delta[t]:+.3f} | {a[t]['ndcg']:.3f} | {b[t]['ndcg']:.3f} | " + " | ".join(cells) + f" | `{latex}` |")


if __name__ == "__main__":
    main()