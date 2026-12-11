#!/usr/bin/env bash
# -----------------------------------------------------------------------------
# reproduce.sh
#
# Re-runs every experiment, from the ARQMath download to the final test runs, following the
# protocol in the README: train on ARQMath-1, make every choice on ARQMath-2, retrain the final
# models on ARQMath-1 + 2 with those choices, evaluate ARQMath-3 once.
#
# Two parts share the data stages:
#   neural system   the GNN encoder (MathGRAFT), its fusion with BM25 and the structural reranker
#   sparse study    BM25 / TF-IDF over formula term schemes and surrounding text, each alone and fused
#                   with the GNN (the traditional-IR study; src.baselines.terms / bm25 / text)
#
# Stages (in order; each writes logs/reproduce/<stage>.log and, when it succeeds, a .done marker):
#
#   download     ARQMath formulas, topics, qrels, evaluation scripts (scripts/setup.sh)
#   index        Parquet formula index                       (src.data.index)
#   qrels        ARQMath-1 qrels re-keyed to v3 visual IDs   (scripts/convert_arqmath1_qrels.py)
#   corpus       visual-ID retrieval corpus                  (src.data.visual_index)
#   bm25         baseline BM25 index (SLT symbols) + dev run
#   official     official ARQMath scripts + trec_eval cross-check on the BM25 dev run
#   sparse       the 12 sparse indexes of the study (term schemes x BM25/TF-IDF) + dev runs
#   text         post collection, text around every formula, 4 text indexes + dev runs
#   graphs       graph vocabularies, then the pretraining graph store
#   pretrain     contrastive pretraining (configs/pretrain_selected.yaml); best.pt by quick dev
#   finetune     fine-tuning on ARQMath-1 (configs/finetune.yaml); best.pt by quick dev MAP′
#   dev          dev runs: GNN, RRF, reranker features, reranker selected on ARQMath-2 (+ 5-fold CV)
#   sparse_dev   sparse study on dev: vs the GNNs, fusion with both GNNs, complementarity,
#                BM25 text fusion (equal RRF, tuned weight with CV, reordering only), dense text
#                (sentence transformer) reordering with CV, failure analysis
#   final        final models on ARQMath-1 + 2: fine-tuning stopped at the dev-selected step,
#                reranker trained with the dev-selected C / depth / α
#   test         ARQMath-3, once: BM25, GNN, RRF, rerank, comparison, official cross-check  (--test)
#   published    score the 20 published ARQMath-3 runs (validation of the evaluation)    (--test)
#   sparse_test  sparse study on ARQMath-3: every variant alone and fused with both GNNs (the
#                pretrained one is run on test here), the dev-selected hybrid, head-to-head with
#                published runs, dense text with the dev-tuned weights, extra measures, failure
#                analysis (--test)
#
# Settings carried from dev to the final models are read from the dev outputs, not hard-coded:
# the fine-tuning step from checkpoints/finetune_pa05/best_ft_pa05.pt and the reranker setting from
# data/processed/rerank/model_base.json. (Our run: step 250; C = 0.1, depth 300, α = 1.0.) The sparse
# configuration carried to test, BEST_SPARSE below, and the dense-text weights, DENSE_WEIGHTS_*, were
# chosen on dev (docs/results_log.md).
#
# GPU training is not bit-for-bit deterministic even with fixed seeds, so a rerun lands close to,
# not exactly on, the reported numbers; the sparse indexes and runs are deterministic. Expect several
# hours of GPU time, ~1.5 hours of CPU time for the sparse indexes, ~100 GB of disk, and ~24 GB of RAM
# for the largest index builds.
#
# Usage:
#   bash scripts/reproduce.sh                   # every stage not yet done, up to (not including) test
#   bash scripts/reproduce.sh --test            # ... and then the one-time test runs
#   bash scripts/reproduce.sh --from dev        # redo `dev` and every later stage
#   bash scripts/reproduce.sh --only sparse     # redo one stage
#   bash scripts/reproduce.sh --dry-run --test  # print the commands without running anything
# Options: --gpu N (CUDA device, default 0), PYTHON=/path/to/python, TREC_EVAL=/path/to/trec_eval,
#          WORKERS=N (processes for index building, default 8)
# -----------------------------------------------------------------------------
set -euo pipefail

cd "$(dirname "$0")/.."
PY="${PYTHON:-python}"
TREC_EVAL="${TREC_EVAL:-$HOME/trec_eval/trec_eval}"
WORKERS="${WORKERS:-8}"
LOG_DIR="logs/reproduce"
STAGES=(download index qrels corpus bm25 official sparse text graphs pretrain finetune dev sparse_dev
        final test published sparse_test)
TEST_STAGES=" test published sparse_test "

# Sparse indexes of the study as "model scheme levels" (the baseline, bm25 over slt_symbols, is built
# by the bm25 stage). Index and run names follow src.baselines.bm25.index_name.
SPARSE_INDEXES=(
  "bm25 latex_words exact"   "bm25 latex_tokens exact"
  "bm25 slt_pairs exact"     "bm25 opt_pairs exact"     "bm25 opt_paths exact"   "bm25 tree_pairs exact"
  "bm25 slt_pairs unified"   "bm25 opt_pairs unified"   "bm25 tree_pairs unified"
  "tfidf latex_words exact"  "tfidf slt_symbols exact"  "tfidf tree_pairs exact"
)
TEXT_CONFIGS=("25 none" "25 words" "50 none" "50 words")  # "window math", src.baselines.text
BEST_SPARSE="bm25_tree_pairs_unified"                     # chosen on dev; the only one carried to test
# Linear weights (base, dense text) for reorder-only fusion, tuned on dev by sparse_dev (--tune, all dev topics)
DENSE_WEIGHTS_BEST="0.55 0.45"                            # BEST_SPARSE + dense text
DENSE_WEIGHTS_HYBRID="0.40 0.60"                          # BEST_SPARSE + fine-tuned GNN (RRF) + dense text
PUBLISHED=(runs/published/DPRL-Task2-CFTED-auto-math-P.tsv                 # TangentCFT2ED
           runs/published/approach0-task2-fusion_alpha05-manual-both-P.tsv)  # best ARQMath-3 run

FROM="" ONLY="" WITH_TEST=0 DRY=0 GPU=0
while [[ $# -gt 0 ]]; do
  case "$1" in
    --from) FROM="$2"; shift 2 ;;
    --only) ONLY="$2"; shift 2 ;;
    --test) WITH_TEST=1; shift ;;
    --dry-run) DRY=1; shift ;;
    --gpu) GPU="$2"; shift 2 ;;
    -h|--help) awk 'NR > 1 && /^#/ { print; next } NR > 1 { exit }' "$0"; exit 0 ;;
    *) echo "unknown option: $1 (see --help)" >&2; exit 2 ;;
  esac
done
for s in "$FROM" "$ONLY"; do
  if [[ -n "$s" && " ${STAGES[*]} " != *" $s "* ]]; then
    echo "unknown stage: $s (stages: ${STAGES[*]})" >&2; exit 2
  fi
done
export CUDA_VISIBLE_DEVICES="$GPU"

# run CMD...: print the command, then run it (only print with --dry-run)
run() {
  echo "+ $*"
  if [[ "$DRY" -eq 0 ]]; then "$@"; fi
}

# value_or PLACEHOLDER CMD...: the command's output, or the placeholder in a dry run
value_or() {
  local placeholder="$1"; shift
  if [[ "$DRY" -eq 1 ]]; then echo "$placeholder"; else "$@"; fi
}

# sparse_name MODEL SCHEME LEVELS: the index name, as src.baselines.bm25.index_name
sparse_name() {
  if [[ "$3" == "exact" ]]; then echo "$1_$2"; else echo "$1_$2_$3"; fi
}

# sparse_runs SPLIT: the baseline run, then the run of every sparse index of the study
sparse_runs() {
  local spec model scheme levels
  echo "runs/bm25_$1.tsv"
  for spec in "${SPARSE_INDEXES[@]}"; do
    read -r model scheme levels <<< "$spec"
    echo "runs/$(sparse_name "$model" "$scheme" "$levels")_$1.tsv"
  done
}

# ---------------------------------------------------------------------------- stages

stage_download() {
  run bash scripts/setup.sh
}

stage_index() {
  run "$PY" -m src.data.index
}

stage_qrels() {
  run "$PY" scripts/convert_arqmath1_qrels.py
}

stage_corpus() {
  run "$PY" -m src.data.visual_index
}

stage_bm25() {
  run "$PY" -m src.baselines.bm25 build --workers "$WORKERS"
  run "$PY" -m src.baselines.bm25 search --split dev
  run "$PY" -m src.eval.evaluate runs/bm25_dev.tsv --split dev
}

stage_official() {
  if [[ ! -x "$TREC_EVAL" ]]; then
    run git clone https://github.com/usnistgov/trec_eval.git "$(dirname "$TREC_EVAL")"
    run make -C "$(dirname "$TREC_EVAL")"
  fi
  run "$PY" -m src.eval.evaluate runs/bm25_dev.tsv --split dev --official --trec-eval "$TREC_EVAL"
}

stage_sparse() {
  local spec model scheme levels runs
  for spec in "${SPARSE_INDEXES[@]}"; do
    read -r model scheme levels <<< "$spec"
    run "$PY" -m src.baselines.bm25 build --model "$model" --scheme "$scheme" --levels "$levels" --workers "$WORKERS"
    run "$PY" -m src.baselines.bm25 search --split dev --name "$(sparse_name "$model" "$scheme" "$levels")"
  done
  # shellcheck disable=SC2207  # run paths contain no spaces
  runs=($(sparse_runs dev))
  run "$PY" -m src.eval.compare "${runs[@]}" --split dev
}

stage_text() {
  local cfg window math
  run bash scripts/setup.sh --with-collection
  run "$PY" -m src.baselines.text extract --workers "$WORKERS"
  for cfg in "${TEXT_CONFIGS[@]}"; do
    read -r window math <<< "$cfg"
    run "$PY" -m src.baselines.text build --window "$window" --math "$math" --workers "$WORKERS"
    run "$PY" -m src.baselines.text search --split dev --name "text_w${window}_$math"
  done
  run "$PY" -m src.eval.compare runs/bm25_dev.tsv runs/text_w{25,50}_{none,words}_dev.tsv --split dev
}

stage_graphs() {
  run "$PY" -m src.data.graph_stats
  run "$PY" -m src.pretrain.graph_store
}

stage_pretrain() {
  run "$PY" -m src.pretrain.train --config configs/pretrain_selected.yaml --out-dir checkpoints/pretrain_rename04
  run cp checkpoints/pretrain_rename04/best.pt checkpoints/pretrain_rename04/best_rename04.pt
}

stage_finetune() {
  # configs/finetune.yaml initialises from checkpoints/pretrain_rename04/best_rename04.pt
  run "$PY" -m src.finetune.train --config configs/finetune.yaml --out-dir checkpoints/finetune_pa05
  run cp checkpoints/finetune_pa05/best.pt checkpoints/finetune_pa05/best_ft_pa05.pt
}

stage_dev() {
  run "$PY" -m src.model.retrieve --checkpoint checkpoints/finetune_pa05/best_ft_pa05.pt --split dev
  run "$PY" -m src.eval.fuse runs/bm25_dev.tsv runs/gnn_best_ft_pa05_dev.tsv --method rrf --run-id rrf_ft_pa05 \
      --out runs/rrf_ft_pa05_dev.tsv
  run "$PY" -m src.rerank.build --split train --judged --qrels all --name train_judged
  run "$PY" -m src.rerank.build --split dev --run runs/rrf_ft_pa05_dev.tsv --depth 500 --name dev_rrf_ft
  run "$PY" -m src.rerank.train --train data/processed/rerank/train_judged.npz \
      --dev data/processed/rerank/dev_rrf_ft.npz --dev-run runs/rrf_ft_pa05_dev.tsv --split dev --features base \
      --model-out data/processed/rerank/model_base.json --out runs/reranked_base_dev.tsv \
      --cv 5 --cv-out runs/reranked_base_cv_dev.tsv
  run "$PY" -m src.eval.compare runs/bm25_dev.tsv runs/gnn_best_ft_pa05_dev.tsv runs/rrf_ft_pa05_dev.tsv \
      runs/reranked_base_cv_dev.tsv --split dev
}

stage_sparse_dev() {
  local runs fused f r g cfg window math t base
  local best="runs/${BEST_SPARSE}_dev.tsv" hybrid="runs/fusion/rrf_${BEST_SPARSE}_ft_pa05_dev.tsv"
  # shellcheck disable=SC2207  # run paths contain no spaces
  runs=($(sparse_runs dev))
  run mkdir -p runs/fusion results
  # The pretrained (unsupervised) GNN as a second neural baseline
  run "$PY" -m src.model.retrieve --checkpoint checkpoints/pretrain_rename04/best_rename04.pt --split dev

  # RQ1/RQ2: the best sparse runs against the fine-tuned GNN alone; generalisation on both trees
  run "$PY" -m src.eval.compare runs/gnn_best_ft_pa05_dev.tsv "$best" runs/bm25_tree_pairs_dev.tsv \
      runs/bm25_slt_pairs_unified_dev.tsv runs/bm25_dev.tsv --split dev
  run "$PY" -m src.eval.compare runs/bm25_tree_pairs_dev.tsv "$best" --split dev

  # RQ3: every sparse run fused with each GNN (RRF), then the complementarity diagnostics
  fused=()
  for f in "${runs[@]}"; do
    r=$(basename "$f" _dev.tsv)
    for g in ft_pa05 rename04; do
      run "$PY" -m src.eval.fuse "$f" "runs/gnn_best_${g}_dev.tsv" --method rrf --run-id "rrf_${r}_$g" \
          --out "runs/fusion/rrf_${r}_${g}_dev.tsv"
    done
    fused+=("runs/fusion/rrf_${r}_ft_pa05_dev.tsv")
  done
  run "$PY" -m src.eval.compare "${fused[@]}" --split dev
  for g in ft_pa05 rename04; do
    run "$PY" -m src.eval.complementarity --split dev --neural "runs/gnn_best_${g}_dev.tsv" \
        --csv "results/complementarity_${g}_dev.csv" "${runs[@]}"
  done

  # Text: equal-weight RRF with formula runs, a tuned weight (5-fold CV), and reordering only
  for cfg in "${TEXT_CONFIGS[@]}"; do
    read -r window math <<< "$cfg"
    t="text_w${window}_$math"
    run "$PY" -m src.eval.fuse runs/bm25_tree_pairs_dev.tsv "runs/${t}_dev.tsv" --method rrf \
        --run-id "rrf_tree_$t" --out "runs/fusion/rrf_tree_${t}_dev.tsv"
    run "$PY" -m src.eval.fuse runs/bm25_tree_pairs_dev.tsv runs/gnn_best_ft_pa05_dev.tsv "runs/${t}_dev.tsv" \
        --method rrf --run-id "rrf_tree_ft_$t" --out "runs/fusion/rrf_tree_ft_${t}_dev.tsv"
  done
  run "$PY" -m src.eval.compare runs/bm25_tree_pairs_dev.tsv runs/fusion/rrf_tree_text_w{25,50}_{none,words}_dev.tsv \
      --split dev
  run "$PY" -m src.eval.compare runs/fusion/rrf_bm25_tree_pairs_ft_pa05_dev.tsv \
      runs/fusion/rrf_tree_ft_text_w{25,50}_{none,words}_dev.tsv --split dev
  for base in "$best" "$hybrid"; do
    for t in text_w25_words text_w50_words; do
      run "$PY" -m src.eval.fuse "$base" "runs/${t}_dev.tsv" --split dev --tune --cv 5
    done
    run "$PY" -m src.eval.fuse "$base" runs/text_w25_words_dev.tsv --split dev --tune --cv 5 --restrict
  done

  # Dense text (sentence transformer), scored only for the candidates of the two bases; reorder only
  run "$PY" -m src.baselines.dense_text --split dev --runs "$best" "$hybrid"
  for base in "$best" "$hybrid"; do
    run "$PY" -m src.eval.fuse "$base" runs/dense_text_w25_dev.tsv --split dev --tune --cv 5 --restrict
  done

  # Where the best sparse run beats or loses to the GNN
  run "$PY" -m src.eval.failure_analysis --split dev "$best" runs/gnn_best_ft_pa05_dev.tsv
}

stage_final() {
  local step settings
  step=$(value_or "<STEP>" "$PY" -c "import torch; print(torch.load('checkpoints/finetune_pa05/best_ft_pa05.pt', map_location='cpu')['step'])" 2>/dev/null)
  if [[ "$DRY" -eq 0 && "$step" -le 0 ]]; then
    echo "dev selected fine-tuning step $step (the pretrained model itself); nothing to retrain" >&2; exit 1
  fi
  settings=$(value_or "<C> <DEPTH> <ALPHA>" "$PY" -c "import json; s = json.load(open('data/processed/rerank/model_base.json'))['settings']; print(s['C'], s['depth'], s['alpha'])")
  echo "dev-selected settings: fine-tuning step $step; reranker C, depth, alpha = $settings"
  run "$PY" -m src.finetune.train --config configs/finetune.yaml --split train+dev --no-quick-dev \
      --stop-at "$step" --out-dir checkpoints/finetune_final
  run "$PY" -m src.rerank.build --split train+dev --judged --qrels all --name train_dev_judged
  # shellcheck disable=SC2086  # settings is three words on purpose
  run "$PY" -m src.rerank.train --train data/processed/rerank/train_dev_judged.npz --features base \
      --fixed $settings --model-out data/processed/rerank/model_final.json
}

stage_test() {
  local depth
  depth=$(value_or "<DEPTH>" "$PY" -c "import json; print(json.load(open('data/processed/rerank/model_final.json'))['settings']['depth'])")
  run "$PY" -m src.baselines.bm25 search --split test
  run "$PY" -m src.model.retrieve --checkpoint checkpoints/finetune_final/final.pt --split test --run-id gnn_ft_final
  run "$PY" -m src.eval.fuse runs/bm25_test.tsv runs/gnn_ft_final_test.tsv --method rrf --run-id rrf_final \
      --out runs/rrf_final_test.tsv
  run "$PY" -m src.rerank.build --split test --run runs/rrf_final_test.tsv --depth "$depth" --name test_rrf_final
  run "$PY" -m src.rerank.train --apply data/processed/rerank/model_final.json \
      --dev data/processed/rerank/test_rrf_final.npz --dev-run runs/rrf_final_test.tsv \
      --out runs/reranked_final_test.tsv
  run "$PY" -m src.eval.compare runs/bm25_test.tsv runs/gnn_ft_final_test.tsv runs/rrf_final_test.tsv \
      runs/reranked_final_test.tsv --split test
  run "$PY" -m src.eval.extra_metrics runs/bm25_test.tsv runs/rrf_final_test.tsv runs/reranked_final_test.tsv --split test
  run "$PY" -m src.eval.evaluate runs/reranked_final_test.tsv --split test --official --trec-eval "$TREC_EVAL"
}

stage_published() {
  run bash scripts/setup.sh --with-runs
  run "$PY" -m src.eval.import_run data/raw/arqmath/runs/arqmath3/task2/*.tsv
  local f
  for f in runs/published/*.tsv; do
    run "$PY" -m src.eval.evaluate "$f" --split test
  done
}

stage_sparse_test() {
  local spec model scheme levels runs
  local best="runs/${BEST_SPARSE}_test.tsv" hybrid="runs/fusion/rrf_${BEST_SPARSE}_ft_final_test.tsv"
  local best_text="runs/fusion/tree_unified_dense_text_test.tsv" hybrid_text="runs/fusion/hybrid_dense_text_test.tsv"
  for spec in "${SPARSE_INDEXES[@]}"; do
    read -r model scheme levels <<< "$spec"
    run "$PY" -m src.baselines.bm25 search --split test --name "$(sparse_name "$model" "$scheme" "$levels")"
  done
  # shellcheck disable=SC2207  # run paths contain no spaces
  runs=($(sparse_runs test))
  run mkdir -p runs/fusion results

  # Every variant alone and fused with each GNN (nothing is selected on test); the pretrained GNN's
  # checkpoint was fixed on dev and uses no judgments, so it needs no retraining
  run "$PY" -m src.model.retrieve --checkpoint checkpoints/pretrain_rename04/best_rename04.pt --split test
  run "$PY" -m src.eval.compare "${runs[@]}" --split test
  run "$PY" -m src.eval.compare "$best" runs/gnn_best_rename04_test.tsv runs/gnn_ft_final_test.tsv runs/bm25_test.tsv \
      --split test
  run "$PY" -m src.eval.complementarity --split test --neural runs/gnn_ft_final_test.tsv \
      --csv results/complementarity_ft_final_test.csv "${runs[@]}"
  run "$PY" -m src.eval.complementarity --split test --neural runs/gnn_best_rename04_test.tsv \
      --csv results/complementarity_rename04_test.csv "${runs[@]}"

  # The dev-selected systems against the GNN, the baseline fusion (bm25 + GNN) and published runs
  run "$PY" -m src.eval.fuse "$best" runs/gnn_ft_final_test.tsv --method rrf --run-id "rrf_${BEST_SPARSE}_ft_final" \
      --out "$hybrid" --split test
  run "$PY" -m src.eval.compare "$best" runs/gnn_ft_final_test.tsv runs/rrf_final_test.tsv "$hybrid" "${PUBLISHED[@]}" \
      --split test
  run "$PY" -m src.eval.compare "$hybrid" runs/rrf_final_test.tsv "${PUBLISHED[@]}" --split test

  # Dense text with the weights tuned on dev, reorder only, against each base
  run "$PY" -m src.baselines.dense_text --split test --runs "$best" "$hybrid"
  # shellcheck disable=SC2086  # the weights are two words on purpose
  run "$PY" -m src.eval.fuse "$best" runs/dense_text_w25_test.tsv --weights $DENSE_WEIGHTS_BEST --restrict --split test \
      --run-id tree_unified_dense_text --out "$best_text"
  # shellcheck disable=SC2086
  run "$PY" -m src.eval.fuse "$hybrid" runs/dense_text_w25_test.tsv --weights $DENSE_WEIGHTS_HYBRID --restrict \
      --split test --run-id hybrid_dense_text --out "$hybrid_text"
  run "$PY" -m src.eval.compare "$best" "$best_text" --split test
  run "$PY" -m src.eval.compare "$hybrid" "$hybrid_text" --split test

  run "$PY" -m src.eval.extra_metrics runs/bm25_test.tsv "$best" runs/gnn_best_rename04_test.tsv runs/gnn_ft_final_test.tsv \
      "$hybrid" "$best_text" "$hybrid_text" --split test

  # Where the best sparse run beats or loses to the GNN, and to the baseline
  run "$PY" -m src.eval.failure_analysis --split test "$best" runs/gnn_ft_final_test.tsv
  run "$PY" -m src.eval.failure_analysis --split test "$best" runs/bm25_test.tsv
}

# ---------------------------------------------------------------------------- driver

if [[ "$DRY" -eq 0 ]]; then mkdir -p "$LOG_DIR" runs; fi
started=0
for stage in "${STAGES[@]}"; do
  [[ "$stage" == "$FROM" ]] && started=1
  if [[ -n "$ONLY" && "$stage" != "$ONLY" ]]; then continue; fi
  if [[ "$TEST_STAGES" == *" $stage "* && "$WITH_TEST" -eq 0 ]]; then
    echo "== $stage: skipped (touches the ARQMath-3 test topics; pass --test)"; continue
  fi
  if [[ -z "$ONLY" && "$started" -eq 0 && -f "$LOG_DIR/$stage.done" ]]; then
    echo "== $stage: done earlier ($LOG_DIR/$stage.done); --from $stage reruns it"; continue
  fi
  echo "== $stage: $(date '+%F %T')"
  if [[ "$DRY" -eq 1 ]]; then
    "stage_$stage"
  else
    "stage_$stage" 2>&1 | tee "$LOG_DIR/$stage.log"
    date '+%F %T' > "$LOG_DIR/$stage.done"
  fi
done
echo "== finished: $(date '+%F %T')"