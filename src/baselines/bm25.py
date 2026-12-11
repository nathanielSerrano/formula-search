"""
Sparse formula retrieval: BM25 or TF-IDF over bags of index terms (src.baselines.terms).

The original baseline is BM25 over SLT symbols and bigrams (scheme slt_symbols); its index
stays in data/processed/bm25 and its runs are named bm25_<split>. Every other index goes to
data/processed/sparse/<name>, with name = <model>_<scheme>[_<extra levels>], and its runs to
runs/<name>_<split>.tsv. Text-context indexes (src.baselines.text) reuse this index class.

  bm25   Okapi BM25 (k1, b) over term counts
  tfidf  (1 + ln tf) * ln(N / df) document weights, L2-normalised (cosine ranking);
         query terms weighted (1 + ln qtf) * idf

Queries are turned into terms with the same scheme and levels as the index (stored in its
params.json), so a search can never mix representations.

Usage (on the server, after `python -m src.data.visual_index`):
    python -m src.baselines.bm25 build                                        # original baseline
    python -m src.baselines.bm25 build --scheme slt_pairs
    python -m src.baselines.bm25 build --model tfidf --scheme latex_tokens
    python -m src.baselines.bm25 build --scheme tree_pairs --levels unified
    python -m src.baselines.bm25 search --split dev                           # original baseline
    python -m src.baselines.bm25 search --split dev --name bm25_slt_pairs
    python -m src.eval.evaluate runs/bm25_slt_pairs_dev.tsv --split dev
"""

from __future__ import annotations

import argparse
import json
import time
from array import array
from collections import Counter
from functools import partial
from multiprocessing import Pool
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import scipy.sparse as sp

from src.baselines.terms import LEVELS, SCHEMES, TREE_SCHEMES, formula_terms, slt_symbol_terms
from src.data.paths import PROCESSED_DIR, REPO_ROOT, VISUAL_INDEX_DIR
from src.data.topics import load_topics
from src.data.visual_index import iter_batches
from src.eval.metrics import MAX_DEPTH, Run
from src.eval.runs import write_run

INDEX_DIR = PROCESSED_DIR / "bm25"   # the original baseline, bm25_slt_symbols
SPARSE_DIR = PROCESSED_DIR / "sparse"
RUNS_DIR = REPO_ROOT / "runs"
BASELINE_NAME = "bm25_slt_symbols"
MODELS = ("bm25", "tfidf")


def tokens(slt: Optional[str], latex: str = "") -> List[str]:
    """Terms of the original baseline (SLT symbols + bigrams); used by src.rerank.build."""
    return slt_symbol_terms(slt, latex)


def index_name(model: str, scheme: str, levels: Sequence[str] = ("exact",)) -> str:
    return "_".join([model, scheme] + [l for l in levels if l != "exact"])


def index_dir(name: str) -> Path:
    return INDEX_DIR if name == BASELINE_NAME else SPARSE_DIR / name


def _terms_batch(rows: Sequence[Tuple[Optional[str], Optional[str], Optional[str]]], scheme: str,
                 levels: Tuple[str, ...]) -> List[List[str]]:
    return [formula_terms(scheme, slt, opt, latex or "", levels) for slt, opt, latex in rows]


# ---------------------------------------------------------------------------
# Index
# ---------------------------------------------------------------------------

class BM25Index:
    """Documents x terms weight matrix (CSC, so query-term columns slice fast); BM25 or TF-IDF."""

    def __init__(self, weights: sp.csc_matrix, vocab: Dict[str, int], doc_ids: List[str], params: dict,
                 idf: Optional[np.ndarray] = None):
        self.weights, self.vocab, self.doc_ids, self.params, self.idf = weights, vocab, doc_ids, params, idf

    @classmethod
    def from_counts(cls, counts: sp.csr_matrix, vocab: Dict[str, int], doc_ids: List[str],
                    k1: float = 1.2, b: float = 0.75, model: str = "bm25", scheme: str = "slt_symbols",
                    levels: Sequence[str] = ("exact",), block: int = 1_000_000) -> "BM25Index":
        """Weights from term counts, computed `block` documents at a time to bound memory."""
        n_docs = counts.shape[0]
        df = np.bincount(counts.indices, minlength=counts.shape[1])
        per_row = np.diff(counts.indptr)
        params = {"model": model, "scheme": scheme, "levels": list(levels), "n_docs": n_docs, "n_terms": len(vocab)}
        if model == "bm25":
            doc_len = np.asarray(counts.sum(axis=1)).ravel().astype(np.float64)
            avg_len = doc_len.mean() if n_docs else 0.0
            idf = np.log(1.0 + (n_docs - df + 0.5) / (df + 0.5))
            params.update(k1=k1, b=b, avg_len=float(avg_len))
        elif model == "tfidf":
            idf = np.log(n_docs / np.maximum(df, 1))
        else:
            raise ValueError(f"unknown model {model!r}; expected one of {MODELS}")

        data = np.empty(counts.nnz, dtype=np.float32)
        for r0 in range(0, n_docs, block):
            r1 = min(r0 + block, n_docs)
            lo, hi = counts.indptr[r0], counts.indptr[r1]
            tf = counts.data[lo:hi].astype(np.float64)
            w = idf[counts.indices[lo:hi]]
            rows = np.repeat(np.arange(r1 - r0), per_row[r0:r1])
            if model == "bm25":
                w = w * tf * (k1 + 1.0) / (tf + k1 * (1.0 - b + b * doc_len[r0:r1][rows] / avg_len))
            else:
                w = w * (1.0 + np.log(tf))
                row_norm = np.sqrt(np.bincount(rows, weights=w * w, minlength=r1 - r0))
                w = w / np.maximum(row_norm, 1e-12)[rows]
            data[lo:hi] = w
        weights = sp.csr_matrix((data, counts.indices, counts.indptr), shape=counts.shape).tocsc()
        return cls(weights, vocab, doc_ids, params, idf.astype(np.float32))

    @property
    def name(self) -> str:
        p = self.params
        return index_name(p.get("model", "bm25"), p.get("scheme", "slt_symbols"), p.get("levels", ["exact"]))

    def query_terms(self, slt: Optional[str], opt: Optional[str], latex: str = "") -> List[str]:
        p = self.params
        return formula_terms(p.get("scheme", "slt_symbols"), slt, opt, latex or "", tuple(p.get("levels", ["exact"])))

    def search(self, query_terms: List[str], k: int = MAX_DEPTH) -> Dict[str, float]:
        qtf = Counter(t for t in query_terms if t in self.vocab)
        if not qtf:
            return {}
        cols = [self.vocab[t] for t in qtf]
        q = np.array([qtf[t] for t in qtf], dtype=np.float32)
        if self.params.get("model", "bm25") == "tfidf":
            q = (1.0 + np.log(q)) * self.idf[cols]
        scores = self.weights[:, cols] @ q
        nonzero = np.flatnonzero(scores)
        if len(nonzero) > k:
            nonzero = nonzero[np.argpartition(-scores[nonzero], k - 1)[:k]]
        return {self.doc_ids[i]: float(scores[i]) for i in nonzero}

    def save(self, out_dir: Path) -> None:
        out_dir.mkdir(parents=True, exist_ok=True)
        sp.save_npz(out_dir / "weights.npz", self.weights)
        (out_dir / "vocab.json").write_text(json.dumps(self.vocab, ensure_ascii=False))
        (out_dir / "doc_ids.txt").write_text("\n".join(self.doc_ids))
        (out_dir / "params.json").write_text(json.dumps(self.params, indent=2))
        if self.idf is not None:
            np.save(out_dir / "idf.npy", self.idf)

    @classmethod
    def load(cls, out_dir: Path = INDEX_DIR) -> "BM25Index":
        if not (out_dir / "weights.npz").exists():
            raise FileNotFoundError(f"No index in {out_dir}; run `python -m src.baselines.bm25 build`")
        idf_path = out_dir / "idf.npy"
        return cls(sp.load_npz(out_dir / "weights.npz").tocsc(),
                   json.loads((out_dir / "vocab.json").read_text()),
                   (out_dir / "doc_ids.txt").read_text().split("\n"),
                   json.loads((out_dir / "params.json").read_text()),
                   np.load(idf_path) if idf_path.exists() else None)


def count_matrix(term_batches: Iterable[List[List[str]]]) -> Tuple[sp.csr_matrix, Dict[str, int]]:
    """Documents x terms count matrix and vocabulary, from batches of per-document term lists."""
    vocab: Dict[str, int] = {}
    indptr, indices, data = array("q", [0]), array("i"), array("f")
    t0 = time.time()
    for docs in term_batches:
        for terms in docs:
            for term, count in Counter(terms).items():
                indices.append(vocab.setdefault(term, len(vocab)))
                data.append(count)
            indptr.append(len(indices))
        print(f"  {len(indptr) - 1:,} documents, {len(vocab):,} terms ({time.time() - t0:.0f}s)", flush=True)
    counts = sp.csr_matrix((np.frombuffer(data, dtype=np.float32), np.frombuffer(indices, dtype=np.int32),
                            np.frombuffer(indptr, dtype=np.int64)), shape=(len(indptr) - 1, len(vocab)))
    return counts, vocab


def build(k1: float, b: float, workers: int, model: str = "bm25", scheme: str = "slt_symbols",
          levels: Sequence[str] = ("exact",), batch_size: int = 20_000,
          visual_index_dir: Path = VISUAL_INDEX_DIR) -> BM25Index:
    """Turn every visual id into its bag of terms and build the weight matrix."""
    doc_ids: List[str] = []

    def batches():
        for batch in iter_batches(["visual_id", "slt", "opt", "latex"], batch_size=batch_size,
                                  out_dir=visual_index_dir):
            doc_ids.extend(batch.column("visual_id").to_pylist())
            yield list(zip(batch.column("slt").to_pylist(), batch.column("opt").to_pylist(),
                           batch.column("latex").to_pylist()))

    work = partial(_terms_batch, scheme=scheme, levels=tuple(levels))
    with Pool(workers) as pool:
        counts, vocab = count_matrix(pool.imap(work, batches()))
    return BM25Index.from_counts(counts, vocab, doc_ids, k1=k1, b=b, model=model, scheme=scheme, levels=levels)


def search_topics(index: BM25Index, split: str, k: int = MAX_DEPTH) -> Run:
    return {t.topic_id: index.search(index.query_terms(t.slt, t.opt, t.latex), k)
            for t in load_topics(split).values()}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)

    p_build = sub.add_parser("build", help="build an index from the visual index")
    p_build.add_argument("--model", choices=MODELS, default="bm25")
    p_build.add_argument("--scheme", choices=SCHEMES, default="slt_symbols")
    p_build.add_argument("--levels", default="exact",
                         help="comma-separated term levels for tree schemes: exact, unified, structure")
    p_build.add_argument("--k1", type=float, default=1.2)
    p_build.add_argument("--b", type=float, default=0.75)
    p_build.add_argument("--workers", type=int, default=8)
    p_build.add_argument("--out-dir", type=Path, help="default: data/processed/bm25 for the baseline, "
                                                       "else data/processed/sparse/<name>")

    p_search = sub.add_parser("search", help="retrieve for every topic of a split and write a run file")
    p_search.add_argument("--split", required=True, help="train/dev/test or arqmath1/2/3")
    p_search.add_argument("--name", default=BASELINE_NAME, help="index name, e.g. bm25_slt_pairs")
    p_search.add_argument("--index-dir", type=Path, help="overrides --name")
    p_search.add_argument("--out", type=Path, help="run file (default runs/<run-id>_<split>.tsv)")
    p_search.add_argument("--run-id", help="default: bm25 for the baseline, else the index name")
    args = parser.parse_args()

    if args.command == "build":
        requested = [l.strip() for l in args.levels.split(",") if l.strip()]
        unknown = [l for l in requested if l not in LEVELS]
        if unknown:
            parser.error(f"unknown levels {unknown}; expected {LEVELS}")
        levels = [l for l in LEVELS if l == "exact" or l in requested]
        if len(levels) > 1 and args.scheme not in TREE_SCHEMES:
            parser.error(f"--levels only applies to tree schemes {TREE_SCHEMES}")
        name = index_name(args.model, args.scheme, levels)
        index = build(args.k1, args.b, args.workers, args.model, args.scheme, levels)
        out_dir = args.out_dir or index_dir(name)
        index.save(out_dir)
        print(f"{name} index saved to {out_dir}: {index.params}")
    else:
        index = BM25Index.load(args.index_dir or index_dir(args.name))
        run_id = args.run_id or ("bm25" if index.name == BASELINE_NAME else index.name)
        run = search_topics(index, args.split)
        out = args.out or RUNS_DIR / f"{run_id}_{args.split}.tsv"
        write_run(run, out, run_id)
        empty = [t for t, docs in run.items() if not docs]
        print(f"Wrote {out} ({len(run)} topics" + (f", {len(empty)} with no results: {empty[:5]}" if empty else "") + ")")


if __name__ == "__main__":
    main()