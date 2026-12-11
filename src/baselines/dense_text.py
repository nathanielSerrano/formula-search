"""
Dense text scores for formula candidates: the text around each candidate formula and around the
topic formula, encoded with a sentence transformer and compared by cosine similarity.

This is the dense counterpart of the BM25 text index (src.baselines.text). It does not search the
collection: it scores only the formulas already retrieved by one or more formula runs, so it is
meant for reordering them with `src.eval.fuse --restrict` (as SSEmb reorders its structural
candidates with Sentence-BERT text similarity).

Text of a formula = its thread title + up to --window tokens on each side of it in its post, from
data/processed/text_context/context.parquet (written by `src.baselines.text extract`); formulas in
the window are written out as words (\\int -> integral). Topics get the same from their title and
question. Candidates with no text at all are left out of the run (they get no text score).

Usage (on the server, after `python -m src.baselines.text extract`; needs sentence-transformers):
    python -m src.baselines.dense_text --split dev \\
        --runs runs/bm25_tree_pairs_unified_dev.tsv runs/fusion/rrf_bm25_tree_pairs_unified_ft_pa05_dev.tsv
    python -m src.eval.fuse runs/bm25_tree_pairs_unified_dev.tsv runs/dense_text_w25_dev.tsv \\
        --split dev --tune --cv 5 --restrict
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path
from typing import Dict, List, Sequence, Set, Tuple

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

from src.baselines.bm25 import RUNS_DIR
from src.baselines.text import CONTEXT_FILE, MATH, MAX_WINDOW, topic_contexts
from src.eval.metrics import Run
from src.eval.runs import read_run, write_run

DEFAULT_MODEL = "sentence-transformers/all-MiniLM-L6-v2"  # the model SSEmb uses


def context_text(title: Sequence[str], left: Sequence[str], right: Sequence[str], window: int,
                 use_title: bool = True) -> str:
    """One string from a context's tokens: title, then the window; formula tokens as their words."""
    def words(tokens: Sequence[str]) -> str:
        return " ".join(t[1:] if t.startswith(MATH) else t for t in tokens if t != MATH).strip()

    around = list(left[max(0, len(left) - window):]) + list(right[:window])
    parts = [words(title)] if use_title else []
    parts.append(words(around))
    return ". ".join(p for p in parts if p)


def candidates(run_paths: Sequence[Path]) -> Dict[str, Set[str]]:
    """{topic id: visual ids retrieved by any of the runs}."""
    out: Dict[str, Set[str]] = {}
    for path in run_paths:
        run, _ = read_run(path)
        for topic, docs in run.items():
            out.setdefault(topic, set()).update(docs)
    return out


def load_contexts(wanted: Set[str], window: int, use_title: bool,
                  context: Path = CONTEXT_FILE) -> Dict[str, str]:
    """{visual id: text} for the wanted visual ids (one pass over the context file)."""
    texts: Dict[str, str] = {}
    value_set = pa.array(sorted(wanted), type=pa.string())
    for batch in pq.ParquetFile(str(context)).iter_batches(
            columns=["visual_id", "title", "left", "right"], batch_size=200_000):
        hit = batch.filter(pc.is_in(batch.column("visual_id"), value_set=value_set))
        if hit.num_rows == 0:
            continue
        for vid, title, left, right in zip(*(hit.column(c).to_pylist()
                                             for c in ("visual_id", "title", "left", "right"))):
            texts[vid] = context_text(title or [], left or [], right or [], window, use_title)
    return texts


def encode(model, texts: List[str], batch_size: int) -> np.ndarray:
    return model.encode(texts, batch_size=batch_size, convert_to_numpy=True,
                        normalize_embeddings=True, show_progress_bar=True)


def score(split: str, run_paths: Sequence[Path], model_name: str, window: int, use_title: bool,
          batch_size: int, device: str) -> Run:
    from sentence_transformers import SentenceTransformer  # only this module needs it

    cands = candidates(run_paths)
    wanted = set().union(*cands.values())
    print(f"{len(cands)} topics, {len(wanted):,} distinct candidates from {len(run_paths)} run(s)", flush=True)

    t0 = time.time()
    texts = load_contexts(wanted, window, use_title)
    usable = {vid: text for vid, text in texts.items() if text}
    print(f"contexts: {len(texts):,} found, {len(usable):,} with text, "
          f"{len(wanted) - len(usable):,} without ({time.time() - t0:.0f} s)", flush=True)

    topics = {tid: context_text(*ctx, window=window, use_title=use_title)
              for tid, ctx in topic_contexts(split).items()}
    missing = sorted(t for t in cands if not topics.get(t))
    if missing:
        print(f"warning: {len(missing)} topics without text: {missing[:5]}", flush=True)

    model = SentenceTransformer(model_name, device=device)
    vids = sorted(usable)
    doc_vecs = encode(model, [usable[v] for v in vids], batch_size)
    row = {v: i for i, v in enumerate(vids)}
    topic_ids = sorted(t for t in cands if topics.get(t))
    topic_vecs = encode(model, [topics[t] for t in topic_ids], batch_size)

    run: Run = {}
    for tid, qvec in zip(topic_ids, topic_vecs):
        docs = [v for v in cands[tid] if v in row]
        sims = doc_vecs[[row[v] for v in docs]] @ qvec
        run[tid] = {v: float(s) for v, s in zip(docs, sims)}
    return run


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--split", required=True, help="train/dev/test or arqmath1/2/3")
    parser.add_argument("--runs", type=Path, nargs="+", required=True, help="formula runs whose candidates are scored")
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--window", type=int, default=25, help=f"tokens on each side, 0..{MAX_WINDOW}")
    parser.add_argument("--no-title", action="store_true", help="leave out the thread title")
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--device", default=None, help="default: cuda if available")
    parser.add_argument("--run-id", help="default dense_text_w<window>[_notitle]")
    parser.add_argument("--out", type=Path, help="default runs/<run-id>_<split>.tsv")
    args = parser.parse_args()
    if not 0 <= args.window <= MAX_WINDOW:
        parser.error(f"--window must be in 0..{MAX_WINDOW}")

    run_id = args.run_id or f"dense_text_w{args.window}" + ("_notitle" if args.no_title else "")
    out = args.out or RUNS_DIR / f"{run_id}_{args.split}.tsv"
    run = score(args.split, args.runs, args.model, args.window, not args.no_title, args.batch_size, args.device)
    write_run(run, out, run_id, depth=0)  # keep every candidate: the union of the runs can exceed 1,000
    print(f"wrote {out} ({sum(len(d) for d in run.values()):,} scores, {len(run)} topics)")


if __name__ == "__main__":
    main()