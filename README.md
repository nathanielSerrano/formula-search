# Formula Search on ARQMath

Final project for **COS 587 – Introduction to Information Retrieval**, University of Southern Maine.

Given a formula from a Math Stack Exchange question, the task is to find relevant formulas in the Math Stack
Exchange archive: Task 2 of the [ARQMath](https://www.cs.rit.edu/~dprl/ARQMath/) lab, whose collection,
queries and relevance judgments are used throughout.

The project studies how far **traditional retrieval (BM25 / TF-IDF)** can go with better formula
preprocessing and representation: LaTeX text, LaTeX tokens, symbols and symbol relations from the formula's
layout and operator trees, generalized variables and numbers, and surrounding text. A dual-branch graph
neural network (GNN) over the same trees serves as the neural baseline, alone and fused with each
sparse run. Every choice is made on ARQMath-2 (dev); ARQMath-3 (test) is evaluated once at the end.

**Headline (ARQMath-3, 76 topics):**

| System | nDCG′ | MAP′ | P′@10 |
|---|---|---|---|
| BM25, SLT symbols (baseline) | 0.604 | 0.396 | 0.579 |
| Fine-tuned GNN | 0.661 | 0.503 | 0.680 |
| BM25, SLT + OPT pairs + generalized copies | 0.729 | 0.523 | 0.630 |
| … + GNN (reciprocal rank fusion) | 0.748 | 0.553 | 0.653 |

Full results, significance tests, and caveats are in [`docs/results_log.md`](docs/results_log.md); data
details are in [`docs/DATA_ACQUISITION.md`](docs/DATA_ACQUISITION.md).

## Paper

The paper, *How Far Can BM25 Go? Structural Representations for Math Formula Retrieval*, is in
[`paper/`](paper/): `paper.tex`, with its tables in `paper/tables/` and the system figure in
`paper/figures/`. Build it with `cd paper && latexmk -pdf paper.tex`.

## Setup

Runs on a Linux server from the repository root. The sparse indexes need CPU and RAM (the largest build
peaks near 18 GB); the GNN needs a CUDA GPU.

```bash
python3.8 -m venv ~/venvs/formula-search
source ~/venvs/formula-search/bin/activate
pip install -r requirements.txt
```

If `pytrec-eval` fails to build, install the binary build and patch it to import on Python 3.8:

```bash
pip install "pytrec-eval-terrier<0.5.10" --only-binary :all:
sed -i '1i from __future__ import annotations' "$VIRTUAL_ENV/lib/python3.8/site-packages/pytrec_eval/__init__.py"
```

## Reproducing the experiments

`scripts/reproduce.sh` runs everything in stages, from the ARQMath download to the one-time test evaluation.
Each stage logs to `logs/reproduce/<stage>.log` and is skipped on a rerun once it has finished.

```bash
bash scripts/reproduce.sh --dry-run --test   # print every command without running anything
bash scripts/reproduce.sh                    # every stage up to (not including) the test runs
bash scripts/reproduce.sh --test             # then the one-time ARQMath-3 runs
bash scripts/reproduce.sh --from sparse      # redo a stage and every later one
bash scripts/reproduce.sh --only sparse      # redo one stage
```

Options: `--gpu N` (CUDA device), `WORKERS=N` (processes for index building), `PYTHON=...`, `TREC_EVAL=...`.
`bash scripts/reproduce.sh --help` lists the stages. Expect several hours of GPU time for the GNN, about
1.5 hours of CPU time for the sparse indexes, and ~100 GB of disk. GPU training is not bit-for-bit
deterministic, so GNN results land close to, not exactly on, the reported numbers; sparse runs are
deterministic.
