# Results log

Raw numbers for the paper, recorded as they come in. Every evaluation uses prime measures
(judged-only), H+M binarisation, and paired randomisation tests (two-sided, * = p < 0.05).
Server logs: `logs/sparse/` on Ant.

Splits: train = ARQMath-1, dev = ARQMath-2 (58 judged topics), test = ARQMath-3 (76 judged topics).

---

## Formula representations, dev (58 topics)

Source: `logs/sparse/dev_compare.log`. Baseline = `bm25` (BM25 over SLT symbols + bigrams, `bm25_slt_symbols`).
BM25 k1 = 1.2, b = 0.75 throughout (not tuned).

| Run | nDCG′ | MAP′ | P′@10 | judged@10 |
|---|---|---|---|---|
| bm25 (baseline, slt_symbols) | 0.5143 | 0.3139 | 0.4517 | 0.4828 |
| bm25_latex_words | 0.2964 | 0.1440 | 0.3000 | 0.1569 |
| bm25_latex_tokens | 0.5099 | 0.2982 | 0.4362 | 0.4966 |
| bm25_slt_pairs | 0.5719 | 0.3581 | 0.4897 | 0.5052 |
| bm25_opt_pairs | 0.5769 | 0.3741 | 0.4966 | 0.4638 |
| bm25_opt_paths | 0.5857 | 0.3860 | 0.5034 | 0.5069 |
| bm25_slt_pairs_unified | 0.5986 | 0.3679 | 0.5034 | 0.5052 |
| bm25_opt_pairs_unified | 0.5952 | 0.3773 | 0.4845 | 0.4707 |
| **bm25_tree_pairs** | **0.6098** | **0.3923** | **0.5155** | 0.5672 |
| tfidf_latex_words | 0.2588 | 0.1207 | 0.3345 | 0.2069 |
| tfidf_slt_symbols | 0.5000 | 0.2992 | 0.4707 | 0.4621 |
| tfidf_tree_pairs | 0.5801 | 0.3594 | 0.5103 | 0.5345 |

### Differences vs baseline (Δ, 95% CI, p, wins/losses/ties)

| Run | Measure | Δ | 95% CI | p | W/L/T |
|---|---|---|---|---|---|
| bm25_latex_tokens | nDCG′ | −0.0044 | [−0.0516, +0.0392] | 0.853 | 30/27/1 |
| | MAP′ | −0.0157 | [−0.0631, +0.0263] | 0.513 | 26/27/5 |
| | P′@10 | −0.0155 | [−0.0672, +0.0397] | 0.627 | 13/19/26 |
| | judged@10 | +0.0138 | [−0.0345, +0.0603] | 0.629 | 23/15/20 |
| bm25_latex_words | nDCG′ | −0.2179 | [−0.2838, −0.1545] | 0.000 * | 9/49/0 |
| | MAP′ | −0.1699 | [−0.2340, −0.1103] | 0.000 * | 9/46/3 |
| | P′@10 | −0.1517 | [−0.2276, −0.0776] | 0.000 * | 10/32/16 |
| | judged@10 | −0.3259 | [−0.4017, −0.2466] | 0.000 * | 4/48/6 |
| bm25_opt_pairs | nDCG′ | +0.0626 | [+0.0245, +0.1054] | 0.002 * | 35/23/0 |
| | MAP′ | +0.0602 | [+0.0221, +0.1023] | 0.004 * | 35/21/2 |
| | P′@10 | +0.0448 | [+0.0034, +0.0914] | 0.063 | 20/13/25 |
| | judged@10 | −0.0190 | [−0.0845, +0.0483] | 0.617 | 19/24/15 |
| bm25_opt_pairs_unified | nDCG′ | +0.0809 | [+0.0338, +0.1297] | 0.002 * | 40/18/0 |
| | MAP′ | +0.0634 | [+0.0206, +0.1079] | 0.007 * | 35/22/1 |
| | P′@10 | +0.0328 | [−0.0172, +0.0845] | 0.251 | 17/13/28 |
| | judged@10 | −0.0121 | [−0.0776, +0.0552] | 0.768 | 23/23/12 |
| bm25_opt_paths | nDCG′ | +0.0713 | [+0.0287, +0.1172] | 0.001 * | 37/20/1 |
| | MAP′ | +0.0721 | [+0.0322, +0.1123] | 0.001 * | 37/17/4 |
| | P′@10 | +0.0517 | [−0.0034, +0.1052] | 0.081 | 22/12/24 |
| | judged@10 | +0.0241 | [−0.0414, +0.0914] | 0.518 | 25/23/10 |
| bm25_slt_pairs | nDCG′ | +0.0576 | [+0.0299, +0.0909] | 0.000 * | 47/10/1 |
| | MAP′ | +0.0443 | [+0.0194, +0.0741] | 0.000 * | 37/16/5 |
| | P′@10 | +0.0379 | [+0.0086, +0.0724] | 0.022 * | 19/6/33 |
| | judged@10 | +0.0224 | [−0.0310, +0.0759] | 0.455 | 20/18/20 |
| bm25_slt_pairs_unified | nDCG′ | +0.0843 | [+0.0476, +0.1228] | 0.000 * | 40/18/0 |
| | MAP′ | +0.0540 | [+0.0236, +0.0868] | 0.001 * | 35/20/3 |
| | P′@10 | +0.0517 | [+0.0190, +0.0897] | 0.006 * | 21/8/29 |
| | judged@10 | +0.0224 | [−0.0414, +0.0862] | 0.539 | 25/19/14 |
| bm25_tree_pairs | nDCG′ | +0.0955 | [+0.0636, +0.1318] | 0.000 * | 52/6/0 |
| | MAP′ | +0.0784 | [+0.0472, +0.1145] | 0.000 * | 44/11/3 |
| | P′@10 | +0.0638 | [+0.0276, +0.1034] | 0.002 * | 22/8/28 |
| | judged@10 | +0.0845 | [+0.0397, +0.1328] | 0.001 * | 27/11/20 |
| tfidf_latex_words | nDCG′ | −0.2555 | [−0.3171, −0.1949] | 0.000 * | 9/49/0 |
| | MAP′ | −0.1931 | [−0.2575, −0.1308] | 0.000 * | 10/44/4 |
| | P′@10 | −0.1172 | [−0.2017, −0.0345] | 0.010 * | 15/31/12 |
| | judged@10 | −0.2759 | [−0.3569, −0.1931] | 0.000 * | 7/45/6 |
| tfidf_slt_symbols | nDCG′ | −0.0143 | [−0.0315, +0.0021] | 0.102 | 23/33/2 |
| | MAP′ | −0.0147 | [−0.0329, +0.0026] | 0.110 | 22/32/4 |
| | P′@10 | +0.0190 | [−0.0190, +0.0603] | 0.415 | 15/13/30 |
| | judged@10 | −0.0207 | [−0.0759, +0.0362] | 0.516 | 16/30/12 |
| tfidf_tree_pairs | nDCG′ | +0.0658 | [+0.0334, +0.1022] | 0.000 * | 40/18/0 |
| | MAP′ | +0.0455 | [+0.0131, +0.0799] | 0.009 * | 35/21/2 |
| | P′@10 | +0.0586 | [+0.0155, +0.1034] | 0.012 * | 25/11/22 |
| | judged@10 | +0.0517 | [−0.0138, +0.1190] | 0.146 | 28/21/9 |

### Index statistics (8,416,812 retrievable visual ids each)

Source: `params.json` and `du -sh` of each index directory on Ant (2026-12-11). Terms / formula = average bag
length (BM25 avg_len); TF-IDF indexes store no avg_len, but use the same bags as their BM25 counterparts.
Counting time = term extraction + counting with 12 workers (only recorded for some builds).

| Index | Vocabulary | Avg. terms / formula | Size on disk | Counting time |
|---|---|---|---|---|
| bm25 (baseline, slt_symbols) | 1,055,432 | 31.18 | 633 MB | 177 s |
| bm25_latex_words | 188,551 | 11.12 | 222 MB | 90 s |
| bm25_latex_tokens | 774,303 | 40.53 | 763 MB | 163 s |
| bm25_slt_pairs | 1,228,884 | 32.67 | 680 MB | 225 s |
| bm25_opt_pairs | 768,315 | 35.49 | 652 MB | 228 s |
| bm25_opt_paths | 4,027,596 | 44.36 | 1.3 GB | 288 s |
| bm25_tree_pairs | 1,934,841 | 67.75 | 1.3 GB | 404 s |
| bm25_slt_pairs_unified | 1,696,565 | 64.93 | 1.1 GB | — |
| bm25_opt_pairs_unified | 1,075,573 | 70.57 | 1.1 GB | — |
| bm25_tree_pairs_unified | 2,709,780 | 135.08 | 2.2 GB | — |
| tfidf_latex_words | 188,551 | (11.12) | 329 MB | — |
| tfidf_slt_symbols | 1,055,432 | (31.18) | 971 MB | — |
| tfidf_tree_pairs | 1,934,841 | (67.75) | 1.9 GB | — |
| text_w25_none | 147,642 | 25.06 words | 500 MB | — |
| text_w25_words | 149,166 | 33.87 words | 593 MB | — |
| text_w50_none | 182,940 | 39.26 words | 701 MB | — |
| text_w50_words | 184,431 | 51.93 words | 829 MB | — |

For comparison, the GNN's corpus embeddings: 8,416,812 × 256 float16 = 4.3 GB per checkpoint (plus the
12.8M-parameter model and a GPU for encoding). TF-IDF indexes are larger than BM25 ones for the same bags
(1.9 GB vs 1.3 GB for tree_pairs), presumably from storing extra per-document data; not investigated.
Server: 16 cores, 31 GB RAM, 12 worker processes. tree_pairs peaked at ~18 GB RAM (old, unblocked weighting code).

Readings: generalised copies roughly double the bag (tree_pairs 67.8 → 135.1 terms, 1.3 → 2.2 GB) and add 40%
vocabulary; opt_paths has the largest vocabulary (4.0M) but no better results than opt_pairs; the best index
(2.2 GB) is about half the size of the GNN's embedding cache.

### Observations (draft)

1. LaTeX as plain words collapses (0.296): word tokenisation discards operators and symbols.
2. Symbol-level terms give the same result whether taken from LaTeX tokens or SLT (0.510 vs 0.514, p = 0.85).
3. Relational terms (pairs, paths) give the significant gains: +0.058 to +0.071 nDCG′.
4. SLT and OPT pairs are about equal alone (0.572 / 0.577) but complementary: combined (tree_pairs) 0.610.
   Mirrors the dual-branch (SLT + OPT) design of the GNN.
5. Generalising variables/numbers (unified level) helps both trees: +0.027 (SLT), +0.018 (OPT) nDCG′.
6. BM25 > TF-IDF for every representation tested.
7. Best sparse (tree_pairs 0.610 / 0.392) vs fine-tuned GNN alone (0.543 / 0.361): significant on nDCG′ only (p = 0.005); P′@10 equal (see below).
8. Caveat: best of 11 variants chosen on 58 dev topics, so dev numbers are optimistic; confirm once on test.

### Best sparse runs vs the fine-tuned GNN alone, dev

Source: `logs/sparse/dev_vs_gnn.log`. Baseline = gnn_best_ft_pa05 (0.5430 / 0.3610 / 0.5224, judged@10 0.5017).

| Run | Measure | Δ | 95% CI | p | W/L/T |
|---|---|---|---|---|---|
| bm25_tree_pairs | nDCG′ | +0.0668 | [+0.0216, +0.1126] | 0.005 * | 43/15/0 |
| | MAP′ | +0.0314 | [−0.0143, +0.0769] | 0.193 | 33/24/1 |
| | P′@10 | −0.0069 | [−0.0621, +0.0466] | 0.857 | 21/21/16 |
| | judged@10 | +0.0655 | [−0.0017, +0.1328] | 0.065 | 31/20/7 |
| bm25_slt_pairs_unified | nDCG′ | +0.0556 | [+0.0155, +0.0976] | 0.010 * | 39/19/0 |
| | MAP′ | +0.0069 | [−0.0356, +0.0491] | 0.749 | 32/24/2 |
| | P′@10 | −0.0190 | [−0.0793, +0.0379] | 0.564 | 20/21/17 |
| | judged@10 | +0.0034 | [−0.0725, +0.0776] | 0.967 | 26/23/9 |
| bm25 (baseline) | nDCG′ | −0.0287 | [−0.0777, +0.0181] | 0.259 | 30/27/1 |
| | MAP′ | −0.0471 | [−0.0965, +0.0010] | 0.066 | 24/32/2 |
| | P′@10 | −0.0707 | [−0.1310, −0.0121] | 0.029 * | 13/29/16 |
| | judged@10 | −0.0190 | [−0.0879, +0.0500] | 0.633 | 22/25/11 |

Reading: original BM25 trails the GNN significantly at the top (P′@10). With structural preprocessing,
BM25 matches the GNN on P′@10 and significantly beats it on nDCG′ (full ranking); MAP′ not significant.
Hypothesis for the failure analysis: pair terms find more partially matching relevant formulas deeper in the ranking.

---

## Each sparse run fused with the fine-tuned GNN (RRF k = 60), dev

Source: `logs/sparse/dev_fusion_ft.log`; fused runs in `runs/fusion/rrf_<run>_ft_pa05_dev.tsv` (pretrained GNN
fusions `..._rename04_dev.tsv` written, not yet compared). Baseline = rrf_bm25_ft_pa05 (0.5992 / 0.3883 / 0.5224,
judged@10 0.6379). GNN alone: 0.5430 / 0.3610 / 0.5224.

| Fused with GNN | nDCG′ | MAP′ | P′@10 | judged@10 | Δ nDCG′ (p, W/L/T) | Δ MAP′ (p) | Δ P′@10 (p) | Δ judged@10 (p) |
|---|---|---|---|---|---|---|---|---|
| bm25 (baseline) | 0.5992 | 0.3883 | 0.5224 | 0.6379 | — | — | — | — |
| bm25_latex_tokens | 0.6113 | 0.3898 | 0.5138 | 0.6155 | +0.0121 (0.258, 31/26/1) | +0.0015 (0.887) | −0.0086 (0.660) | −0.0224 (0.320) |
| bm25_latex_words | 0.5517 | 0.3518 | 0.5207 | 0.4483 | −0.0475 (0.000 *, 17/41/0) | −0.0364 (0.007 *) | −0.0017 (1.000) | −0.1897 (0.000 *) |
| bm25_opt_pairs | 0.6188 | 0.4113 | 0.5276 | 0.5983 | +0.0196 (0.227, 33/25/0) | +0.0230 (0.115) | +0.0052 (0.859) | −0.0397 (0.040 *) |
| bm25_opt_pairs_unified | 0.6239 | 0.4097 | 0.5414 | 0.5741 | +0.0246 (0.147, 29/29/0) | +0.0215 (0.193) | +0.0190 (0.334) | −0.0638 (0.002 *) |
| bm25_opt_paths | 0.6264 | 0.4210 | 0.5276 | 0.6121 | +0.0271 (0.065, 35/22/1) | +0.0327 (0.016 *) | +0.0052 (0.825) | −0.0259 (0.126) |
| bm25_slt_pairs | 0.6331 | 0.4113 | 0.5328 | 0.6552 | +0.0339 (0.000 *, 48/10/0) | +0.0230 (0.007 *) | +0.0103 (0.467) | +0.0172 (0.255) |
| bm25_slt_pairs_unified | 0.6345 | 0.4089 | 0.5207 | 0.6431 | +0.0353 (0.001 *, 34/24/0) | +0.0206 (0.085) | −0.0017 (1.000) | +0.0052 (0.826) |
| **bm25_tree_pairs** | **0.6420** | **0.4203** | 0.5328 | 0.6483 | +0.0428 (0.000 *, 46/12/0) | +0.0320 (0.000 *) | +0.0103 (0.544) | +0.0103 (0.597) |
| tfidf_latex_words | 0.5394 | 0.3465 | 0.5293 | 0.4431 | −0.0599 (0.000 *, 13/45/0) | −0.0418 (0.005 *) | +0.0069 (0.798) | −0.1948 (0.000 *) |
| tfidf_slt_symbols | 0.5894 | 0.3797 | 0.5224 | 0.6379 | −0.0098 (0.041 *, 24/32/2) | −0.0086 (0.187) | +0.0000 (1.000) | −0.0000 (1.000) |
| tfidf_tree_pairs | 0.6227 | 0.4044 | 0.5259 | 0.6431 | +0.0234 (0.030 *, 33/25/0) | +0.0161 (0.170) | +0.0034 (0.906) | +0.0052 (0.868) |

95% CIs are in the server log.

### Gain retained through fusion (nDCG′)

| Run | Alone | Fused | Gain alone vs bm25 | Gain fused vs rrf_bm25 | Share kept |
|---|---|---|---|---|---|
| latex_tokens | 0.5099 | 0.6113 | −0.0044 | +0.0121 | — |
| slt_pairs | 0.5719 | 0.6331 | +0.0576 | +0.0339 | 59% |
| opt_pairs | 0.5769 | 0.6188 | +0.0626 | +0.0196 | 31% |
| opt_paths | 0.5857 | 0.6264 | +0.0713 | +0.0271 | 38% |
| slt_pairs_unified | 0.5986 | 0.6345 | +0.0843 | +0.0353 | 42% |
| opt_pairs_unified | 0.5952 | 0.6239 | +0.0809 | +0.0246 | 30% |
| tree_pairs | 0.6098 | 0.6420 | +0.0955 | +0.0428 | 45% |
| tfidf_tree_pairs | 0.5801 | 0.6227 | +0.0658 | +0.0234 | 36% |

### Observations (draft)

1. Sparse improvements partly survive fusion with the GNN: 30–60% of the alone gain. Best fused system
   (tree_pairs + GNN, 0.642 / 0.420) significantly beats the old fusion (0.599 / 0.388) on nDCG′ and MAP′.
2. Variable/number generalisation is nearly absorbed by the GNN: unified adds +0.0267 (SLT) / +0.0183 (OPT) alone,
   but only +0.0014 / +0.0051 fused. Explanation: the GNN's contrastive pretraining used consistent variable
   renaming (p_rename 0.4), so it already learned variable invariance.
3. Best alone ≠ best in fusion: OPT pairs ≥ SLT pairs alone (0.577 vs 0.572), but SLT pairs fuse better
   (0.633 vs 0.619; 48/10 W/L, the most consistent). LaTeX tokens = SLT symbols alone but fuse better (0.611 vs
   0.599, n.s.). To check with the overlap diagnostics (src.eval.complementarity).
4. All fusion gains are below rank 10: P′@10 is 0.51–0.54 for every fused run, no significant differences.
5. Caveat (pool bias): OPT-based fusions bring more unjudged formulas into the top 10 (judged@10 0.574–0.598 vs
   0.638; significant for opt_pairs and opt_pairs_unified), so prime measures rest on less evidence for them.

---

## Complementarity diagnostics (src.eval.complementarity), dev

Source: `logs/sparse/complementarity_{ft_pa05,rename04}_dev.log`, CSVs in `results/complementarity_*_dev.csv`.
ρ = Spearman of per-topic nDCG′ (sparse alone vs neural alone). overlap@100 = Jaccard of relevant formulas
(grade ≥ 2) in each top 100. only@100 = relevant formulas per topic in the sparse top 100 but not the neural top 100.

### Fused with the fine-tuned GNN (gnn_best_ft_pa05: 0.5430 / 0.3610 / 0.5224)

| Sparse run | Alone nDCG′ | Fused nDCG′ | Fused MAP′ | Fused P′@10 | Δ neural (p) | Δ base (p) | ρ | overlap@100 | only@100 |
|---|---|---|---|---|---|---|---|---|---|
| bm25 | 0.5143 | 0.5992 | 0.3883 | 0.5224 | +0.0563 (0.000 *) | +0.0000 (1.000) | 0.73 | 0.364 | 4.53 |
| bm25_latex_tokens | 0.5099 | 0.6113 | 0.3898 | 0.5138 | +0.0683 (0.000 *) | +0.0121 (0.258) | 0.54 | 0.297 | 4.72 |
| bm25_latex_words | 0.2964 | 0.5517 | 0.3518 | 0.5207 | +0.0088 (0.549) | −0.0475 (0.000 *) | 0.10 | 0.107 | 1.57 |
| bm25_opt_pairs | 0.5769 | 0.6188 | 0.4113 | 0.5276 | +0.0758 (0.000 *) | +0.0196 (0.227) | 0.70 | 0.384 | 4.72 |
| bm25_opt_pairs_unified | 0.5952 | 0.6239 | 0.4097 | 0.5414 | +0.0809 (0.000 *) | +0.0246 (0.147) | 0.71 | 0.436 | 3.76 |
| bm25_opt_paths | 0.5857 | 0.6264 | 0.4210 | 0.5276 | +0.0834 (0.000 *) | +0.0271 (0.065) | 0.74 | 0.354 | 5.38 |
| bm25_slt_pairs | 0.5719 | 0.6331 | 0.4113 | 0.5328 | +0.0902 (0.000 *) | +0.0339 (0.000 *) | 0.72 | 0.377 | 5.48 |
| bm25_slt_pairs_unified | 0.5986 | 0.6345 | 0.4089 | 0.5207 | +0.0916 (0.000 *) | +0.0353 (0.001 *) | 0.76 | 0.424 | 5.05 |
| bm25_tree_pairs | 0.6098 | 0.6420 | 0.4203 | 0.5328 | +0.0991 (0.000 *) | +0.0428 (0.000 *) | 0.76 | 0.383 | 6.12 |
| tfidf_latex_words | 0.2588 | 0.5394 | 0.3465 | 0.5293 | −0.0036 (0.738) | −0.0599 (0.000 *) | 0.16 | 0.122 | 1.47 |
| tfidf_slt_symbols | 0.5000 | 0.5894 | 0.3797 | 0.5224 | +0.0464 (0.000 *) | −0.0098 (0.041 *) | 0.74 | 0.333 | 3.93 |
| tfidf_tree_pairs | 0.5801 | 0.6227 | 0.4044 | 0.5259 | +0.0797 (0.000 *) | +0.0234 (0.030 *) | 0.74 | 0.355 | 5.17 |

### Fused with the pretrained GNN (gnn_best_rename04: 0.5281 / 0.3309 / 0.4862)

| Sparse run | Alone nDCG′ | Fused nDCG′ | Fused MAP′ | Fused P′@10 | Δ neural (p) | Δ base (p) | ρ | overlap@100 | only@100 |
|---|---|---|---|---|---|---|---|---|---|
| bm25 | 0.5143 | 0.5899 | 0.3736 | 0.5121 | +0.0618 (0.000 *) | +0.0000 (1.000) | 0.72 | 0.316 | 4.95 |
| bm25_latex_tokens | 0.5099 | 0.5987 | 0.3721 | 0.4983 | +0.0706 (0.000 *) | +0.0088 (0.440) | 0.49 | 0.269 | 5.16 |
| bm25_latex_words | 0.2964 | 0.5310 | 0.3242 | 0.4862 | +0.0029 (0.841) | −0.0589 (0.000 *) | 0.07 | 0.119 | 1.60 |
| bm25_opt_pairs | 0.5769 | 0.6088 | 0.3915 | 0.5224 | +0.0807 (0.000 *) | +0.0189 (0.254) | 0.68 | 0.375 | 4.98 |
| bm25_opt_pairs_unified | 0.5952 | 0.6194 | 0.3939 | 0.5345 | +0.0912 (0.000 *) | +0.0295 (0.108) | 0.69 | 0.424 | 4.14 |
| bm25_opt_paths | 0.5857 | 0.6191 | 0.4052 | 0.5224 | +0.0910 (0.000 *) | +0.0292 (0.066) | 0.70 | 0.315 | 5.83 |
| bm25_slt_pairs | 0.5719 | 0.6243 | 0.3973 | 0.5172 | +0.0962 (0.000 *) | +0.0344 (0.000 *) | 0.69 | 0.323 | 6.03 |
| bm25_slt_pairs_unified | 0.5986 | 0.6264 | 0.3947 | 0.5172 | +0.0983 (0.000 *) | +0.0365 (0.000 *) | 0.72 | 0.363 | 5.66 |
| bm25_tree_pairs | 0.6098 | 0.6349 | 0.4051 | 0.5310 | +0.1068 (0.000 *) | +0.0450 (0.000 *) | 0.72 | 0.337 | 6.57 |
| tfidf_latex_words | 0.2588 | 0.5182 | 0.3140 | 0.5086 | −0.0100 (0.405) | −0.0717 (0.000 *) | 0.14 | 0.126 | 1.53 |
| tfidf_slt_symbols | 0.5000 | 0.5801 | 0.3645 | 0.5138 | +0.0520 (0.000 *) | −0.0098 (0.028 *) | 0.73 | 0.308 | 4.41 |
| tfidf_tree_pairs | 0.5801 | 0.6136 | 0.3874 | 0.5276 | +0.0854 (0.000 *) | +0.0237 (0.019 *) | 0.70 | 0.339 | 5.55 |

### Across runs (computed from the tables above, 12 runs; 10 without the latex_words runs)

| Neural run | Spearman(alone, fused) | Spearman(only@100, fused) |
|---|---|---|
| fine-tuned | 0.92 (0.85 without latex_words) | 0.85 (0.73) |
| pretrained | 0.92 (0.87) | 0.82 (0.68) |

Alone quality is the main predictor of fused quality; overlap explains the exceptions below.

### Observations (draft)

1. SLT vs OPT pairs: equal alone (0.572 / 0.577), similar overlap (0.377 / 0.384), but SLT pairs find more relevant
   formulas the GNN misses (only@100 5.48 vs 4.72; pretrained 6.03 vs 4.98) → fuse better (0.633 vs 0.619).
2. Generalisation is absorbed because it makes the sparse ranking more like the GNN's: unified raises overlap and
   lowers only@100 for both trees and both GNNs (SLT 0.377→0.424, 5.48→5.05; OPT 0.384→0.436, 4.72→3.76;
   pretrained SLT 0.323→0.363, 6.03→5.66; OPT 0.375→0.424, 4.98→4.14). Consistent with the GNN's
   variable-renaming pretraining. Strongest mechanistic result.
3. LaTeX tokens vs SLT symbols: equal alone, but LaTeX tokens succeed on different topics from the GNN (ρ 0.54 vs
   0.73) and overlap least (0.297); fused 0.611 vs 0.599 (n.s.). Different source data (LaTeX vs MathML) → more
   complementary.
4. tree_pairs has the most unique relevant formulas (6.12 / 6.57) and is the best fused run with both GNNs.
5. Fine-tuning raises the GNN's overlap with every sparse run (e.g. bm25 0.316 → 0.364): supervision moves it
   toward what BM25 finds. Sparse runs add slightly more to the pretrained GNN (Δ base tree_pairs +0.045 vs +0.043).
   Same pattern with both, so conclusions do not depend on supervised fine-tuning. Best fused: 0.642 vs 0.635.
6. A weak sparse run neither helps nor hurts: latex_words + GNN ≈ GNN alone (Δ +0.009, p = 0.55).

---

## tree_pairs_unified and the text component, dev

Source: `logs/sparse/dev_text.log`, `logs/sparse/dev_text_fused.log`.

### Alone, vs baseline bm25 (0.5143 / 0.3139 / 0.4517, judged@10 0.4828)

| Run | nDCG′ | MAP′ | P′@10 | judged@10 | Δ nDCG′ (p, W/L/T) | Δ MAP′ (p) | Δ P′@10 (p) |
|---|---|---|---|---|---|---|---|
| **bm25_tree_pairs_unified** | **0.6478** | **0.4045** | 0.5103 | 0.5638 | +0.1335 [+0.0913, +0.1769] (0.000 *, 47/11/0) | +0.0906 (0.000 *) | +0.0586 (0.006 *) |
| text_w25_none | 0.0908 | 0.0564 | 0.1103 | 0.0103 | −0.4235 (0.000 *, 5/52/1) | −0.2575 (0.000 *) | −0.3414 (0.000 *) |
| text_w25_words | 0.1054 | 0.0628 | 0.1310 | 0.0172 | −0.4089 (0.000 *, 5/52/1) | −0.2511 (0.000 *) | −0.3207 (0.000 *) |
| text_w50_none | 0.0853 | 0.0594 | 0.1138 | 0.0086 | −0.4290 (0.000 *, 5/52/1) | −0.2545 (0.000 *) | −0.3379 (0.000 *) |
| text_w50_words | 0.0947 | 0.0613 | 0.1172 | 0.0138 | −0.4196 (0.000 *, 5/52/1) | −0.2525 (0.000 *) | −0.3345 (0.000 *) |

### Equal-weight RRF with text

| Fusion | nDCG′ | MAP′ | P′@10 | judged@10 | Δ nDCG′ vs base (p, W/L/T) | Δ MAP′ (p) | Δ P′@10 (p, W/L/T) |
|---|---|---|---|---|---|---|---|
| base: bm25_tree_pairs | 0.6098 | 0.3923 | 0.5155 | 0.5672 | — | — | — |
| tree + text_w25_none | 0.5752 | 0.3644 | 0.5190 | 0.3224 | −0.0347 (0.000 *, 8/48/2) | −0.0279 (0.016 *) | +0.0034 (0.807, 5/5/48) |
| tree + text_w25_words | 0.5807 | 0.3792 | 0.5172 | 0.3276 | −0.0291 (0.004 *, 10/46/2) | −0.0131 (0.313) | +0.0017 (1.000, 5/5/48) |
| tree + text_w50_none | 0.5827 | 0.3797 | 0.5241 | 0.3259 | −0.0271 (0.007 *, 8/47/3) | −0.0126 (0.368) | +0.0086 (0.189, 5/1/52) |
| tree + text_w50_words | 0.5825 | 0.3836 | 0.5224 | 0.3345 | −0.0273 (0.007 *, 9/46/3) | −0.0087 (0.553) | +0.0069 (0.365, 5/2/51) |
| base: rrf_bm25_tree_pairs_ft_pa05 | 0.6420 | 0.4203 | 0.5328 | 0.6483 | — | — | — |
| tree + GNN + text_w25_none | 0.6248 | 0.4057 | 0.5397 | 0.6466 | −0.0172 (0.001 *, 10/44/4) | −0.0146 (0.072) | +0.0069 (0.124, 4/0/54) |
| tree + GNN + text_w25_words | 0.6276 | 0.4164 | 0.5379 | 0.6466 | −0.0145 (0.008 *, 9/44/5) | −0.0039 (0.638) | +0.0052 (0.250, 3/0/55) |
| tree + GNN + text_w50_none | 0.6279 | 0.4132 | 0.5397 | 0.6466 | −0.0142 (0.022 *, 8/46/4) | −0.0071 (0.381) | +0.0069 (0.121, 4/0/54) |
| tree + GNN + text_w50_words | 0.6297 | 0.4177 | 0.5379 | 0.6448 | −0.0124 (0.073, 7/46/5) | −0.0026 (0.749) | +0.0052 (0.241, 3/0/55) |

### Observations (draft)

1. tree_pairs_unified (both trees + generalisation) is the best formula run: 0.648 / 0.405 / 0.510, above
   tree_pairs + GNN fused (0.642) and the October reranker (CV 0.610) on nDCG′. Now best of 12 variants on dev:
   confirm on test.
2. Text alone is weak (0.085–0.105 nDCG′) but nearly unjudged: judged@10 0.009–0.017. The Task 2 pools come from
   formula-retrieval systems, so context-retrieved formulas were rarely assessed; prime measures say little about
   text. Pool-bias limitation for the paper.
3. Writing LaTeX out as words (term expansion) helps text slightly: w25 0.105 vs 0.091, w50 0.095 vs 0.085.
   ±25 ≥ ±50.
4. Equal-weight RRF with text hurts nDCG′ (−0.027 to −0.035 with formula alone; −0.012 to −0.017 with formula + GNN)
   and halves judged@10 (formula + text). In the 3-way fusion P′@10 never drops (W/L 4/0, 3/0), n.s.
   Next: tuned linear weight with 5-fold CV (logs/sparse/dev_text_tuned.log).

---

## Tuned text fusion and tree_pairs_unified checks, dev

### Tuned linear fusion with text (min-max scores, weight of text tuned on nDCG′, 5-fold CV)

Source: `logs/sparse/dev_text_tuned.log`. New base run: rrf_bm25_tree_pairs_unified_ft_pa05 (RRF of
tree_pairs_unified and the fine-tuned GNN) = 0.6530 / 0.4218 / 0.5379, judged@10 0.6483.

| Base + text | nDCG′ at text weight 0 / 0.05 / 0.10 / 0.25 / 0.50 / 1.00 | Best weight | Fold weights | 5-fold CV nDCG′ |
|---|---|---|---|---|
| tree_pairs_unified + text_w25_words | 0.6478 / 0.6411 / 0.6358 / 0.6230 / 0.6078 / 0.1074 | 0.00 | 0,0,0,0,0 | 0.6478 |
| tree_pairs_unified + GNN + text_w25_words | 0.6530 / 0.6426 / 0.6354 / 0.6164 / 0.5954 / 0.1054 | 0.00 | 0,0,0,0,0 | 0.6530 |
| tree_pairs_unified + text_w50_words | 0.6478 / 0.6409 / 0.6364 / 0.6240 / 0.6057 / 0.0968 | 0.00 | 0,0,0,0,0 | 0.6478 |
| tree_pairs_unified + GNN + text_w50_words | 0.6530 / 0.6431 / 0.6361 / 0.6181 / 0.5961 / 0.0947 | 0.00 | 0,0,0,0,0 | 0.6530 |

nDCG′ falls monotonically with the text weight; every fold picks weight 0. Under prime evaluation, text adds
nothing to formula retrieval here (see pool-bias caveat: text runs' judged@10 ≈ 0.01).

### tree_pairs_unified in the complementarity table (fine-tuned GNN)

| Sparse run | Alone nDCG′ | Fused nDCG′ | Fused MAP′ | Fused P′@10 | Δ neural (p) | Δ base (p) | ρ | overlap@100 | only@100 |
|---|---|---|---|---|---|---|---|---|---|
| bm25_tree_pairs | 0.6098 | 0.6420 | 0.4203 | 0.5328 | +0.0991 (0.000 *) | +0.0428 (0.000 *) | 0.76 | 0.383 | 6.12 |
| bm25_tree_pairs_unified | 0.6478 | 0.6530 | 0.4218 | 0.5379 | +0.1101 (0.000 *) | +0.0538 (0.000 *) | 0.78 | 0.453 | 4.90 |

(All other rows unchanged from the earlier table.)

### Direct comparisons

| Comparison | Measure | Δ | 95% CI | p | W/L/T |
|---|---|---|---|---|---|
| tree_pairs_unified vs tree_pairs | nDCG′ | +0.0380 | [+0.0105, +0.0665] | 0.011 * | 33/25/0 |
| | MAP′ | +0.0122 | [−0.0058, +0.0303] | 0.207 | 31/27/0 |
| | P′@10 | −0.0052 | [−0.0241, +0.0138] | 0.724 | 9/11/38 |
| | judged@10 | −0.0034 | [−0.0379, +0.0328] | 0.927 | 16/22/20 |
| tree_pairs_unified vs fine-tuned GNN | nDCG′ | +0.1048 | [+0.0677, +0.1430] | 0.000 * | 49/9/0 |
| | MAP′ | +0.0435 | [+0.0047, +0.0828] | 0.034 * | 39/18/1 |
| | P′@10 | −0.0121 | [−0.0672, +0.0397] | 0.715 | 21/21/16 |
| | judged@10 | +0.0621 | [−0.0103, +0.1345] | 0.113 | 29/20/9 |

### Observations (draft)

1. Text: tuned weight 0 in every fold, both windows, with and without the GNN. Negative result for text under prime
   evaluation; plausible causes: pool bias (text-retrieved formulas unjudged) and Task 2 relevance being mostly
   about the formula itself.
2. tree_pairs_unified beats the fine-tuned GNN significantly on nDCG′ (+0.105, 49/9) and MAP′ (+0.044, p = 0.034);
   P′@10 equal (−0.012, p = 0.72).
3. Adding generalisation to tree_pairs: +0.038 alone (p = 0.011) but only +0.011 fused (0.642 → 0.653); overlap with
   the GNN rises 0.383 → 0.453 and only@100 falls 6.12 → 4.90. Same absorption pattern as for each tree alone.
4. With the strongest sparse run, the GNN adds little: 0.648 → 0.653 nDCG′ (+0.005), 0.405 → 0.422 MAP′,
   0.510 → 0.538 P′@10. With the naive baseline, fusion added +0.085 nDCG′. Complementarity shrinks as the sparse
   representation captures structure and generalisation; what remains is mostly at the top (P′@10).
   (Significance of fused vs alone for tree_pairs_unified not tested on dev. On test, with the final fine-tuned
   GNN, the hybrid is significantly above tree_pairs_unified alone: +0.019 nDCG′ p = 0.001, +0.030 MAP′ p < 0.001;
   see "Head-to-head on test" below.)

### Text as reordering only (fuse.py --restrict: keep only the base run's formulas), dev

Source: `logs/sparse/dev_text_restricted.log`. No unjudged formulas can enter, so this separates pool bias from
the value of the text signal.

| Base + text_w25_words (restricted) | Weight 0 | 0.05 / 0.25 / 0.50 / 0.80 / 1.00 | Best (in-sample) | 5-fold CV | Fold weights |
|---|---|---|---|---|---|
| tree_pairs_unified | 0.6478 | 0.6481 / 0.6490 / 0.6518 / 0.6558 / 0.6003 | 0.6558 (w 0.80; MAP′ 0.4185, P′@10 0.5241, judged@10 0.4655) | 0.6451 / 0.4045 / 0.5086, judged@10 0.4879 | 0.8, 0.8, 0.8, 0.3, 0.6 |
| tree_pairs_unified + GNN (RRF) | 0.6530 | 0.6532 / 0.6536 / 0.6574 / 0.6618 / 0.6048 | 0.6618 (w 0.80; MAP′ 0.4364, P′@10 0.5448, judged@10 0.5190) | 0.6496 / 0.4231 / 0.5379, judged@10 0.5431 | 0.8, 0.8, 0.85, 0.15, 0.75 |

Reading:
1. Pool bias explains the large losses of unrestricted fusion: restricted, even heavy text weights cost almost nothing.
2. No robust benefit: in-sample +0.008 / +0.009 nDCG′, but cross-validated −0.003 / −0.003 vs no text; fold weights
   unstable (0.15–0.85).
3. Text carries some signal (reordering the formula candidates by text alone still gives 0.600 / 0.605) but mostly
   information the formula ranking already has.
Paper statement: surrounding text gives no robust improvement on ARQMath Task 2; naive fusion hurts mainly via
unjudged formulas; restricted to reordering, the in-sample gain vanishes under cross-validation.

---

## TEST (ARQMath-3, 76 topics): all sparse variants, alone and fused

Source: `logs/sparse/test_compare.log`, `logs/sparse/complementarity_ft_final_test.log`,
`results/complementarity_ft_final_test.csv`. Configurations were fixed on dev; every variant is reported, nothing
selected on test. Neural run: gnn_ft_final (trained on train + dev) = 0.6606 / 0.5027 / 0.6803.

### Alone, vs baseline bm25 (0.6042 / 0.3959 / 0.5789, judged@10 0.5697)

| Run | nDCG′ | MAP′ | P′@10 | judged@10 | Δ nDCG′ [95% CI] (p, W/L/T) | Δ MAP′ (p) | Δ P′@10 (p) |
|---|---|---|---|---|---|---|---|
| bm25_latex_words | 0.3565 | 0.1934 | 0.4158 | 0.3224 | −0.2477 [−0.3005, −0.1972] (0.000 *, 7/69/0) | −0.2025 (0.000 *) | −0.1632 (0.000 *) |
| bm25_latex_tokens | 0.6226 | 0.4056 | 0.5776 | 0.6066 | +0.0185 [−0.0156, +0.0507] (0.285, 43/33/0) | +0.0097 (0.589) | −0.0013 (1.000) |
| bm25_slt_pairs | 0.6554 | 0.4476 | 0.6211 | 0.6934 | +0.0512 [+0.0221, +0.0844] (0.001 *, 46/29/1) | +0.0516 (0.003 *) | +0.0421 (0.036 *) |
| bm25_opt_pairs | 0.6939 | 0.4840 | 0.6342 | 0.6592 | +0.0897 [+0.0521, +0.1276] (0.000 *, 55/21/0) | +0.0880 (0.000 *) | +0.0553 (0.027 *) |
| bm25_opt_paths | 0.6885 | 0.4894 | 0.6553 | 0.7171 | +0.0843 [+0.0481, +0.1221] (0.000 *, 55/21/0) | +0.0934 (0.000 *) | +0.0763 (0.005 *) |
| bm25_slt_pairs_unified | 0.6836 | 0.4776 | 0.6303 | 0.7013 | +0.0795 [+0.0432, +0.1196] (0.000 *, 54/22/0) | +0.0817 (0.000 *) | +0.0513 (0.026 *) |
| bm25_opt_pairs_unified | 0.7044 | 0.5059 | 0.6316 | 0.6566 | +0.1002 [+0.0541, +0.1465] (0.000 *, 53/23/0) | +0.1099 (0.000 *) | +0.0526 (0.051) |
| bm25_tree_pairs | 0.7063 | 0.4918 | 0.6276 | 0.7500 | +0.1022 [+0.0696, +0.1376] (0.000 *, 62/14/0) | +0.0958 (0.000 *) | +0.0487 (0.017 *) |
| **bm25_tree_pairs_unified** | **0.7293** | **0.5227** | 0.6303 | 0.7566 | +0.1252 [+0.0837, +0.1690] (0.000 *, 61/15/0) | +0.1268 (0.000 *) | +0.0513 (0.034 *) |
| tfidf_latex_words | 0.3284 | 0.1739 | 0.4303 | 0.3145 | −0.2758 [−0.3231, −0.2294] (0.000 *, 4/72/0) | −0.2221 (0.000 *) | −0.1487 (0.000 *) |
| tfidf_slt_symbols | 0.5677 | 0.3731 | 0.5842 | 0.5303 | −0.0364 [−0.0565, −0.0178] (0.000 *, 18/58/0) | −0.0229 (0.018 *) | +0.0053 (0.744) |
| tfidf_tree_pairs | 0.6732 | 0.4605 | 0.6382 | 0.7342 | +0.0690 [+0.0388, +0.1007] (0.000 *, 54/22/0) | +0.0646 (0.000 *) | +0.0592 (0.008 *) |

### Fused with gnn_ft_final (RRF), complementarity diagnostics

| Sparse run | Alone nDCG′ | Fused nDCG′ | Fused MAP′ | Fused P′@10 | Δ neural (p) | Δ base (p) | ρ | overlap@100 | only@100 |
|---|---|---|---|---|---|---|---|---|---|
| bm25 | 0.6042 | 0.7153 | 0.5170 | 0.6421 | +0.0546 (0.000 *) | +0.0000 (1.000) | 0.61 | 0.366 | 5.38 |
| bm25_latex_tokens | 0.6226 | 0.7259 | 0.5243 | 0.6382 | +0.0653 (0.000 *) | +0.0106 (0.198) | 0.60 | 0.377 | 5.92 |
| bm25_latex_words | 0.3565 | 0.6510 | 0.4603 | 0.6329 | −0.0096 (0.357) | −0.0643 (0.000 *) | 0.33 | 0.184 | 2.30 |
| bm25_opt_pairs | 0.6939 | 0.7406 | 0.5466 | 0.6487 | +0.0800 (0.000 *) | +0.0254 (0.005 *) | 0.63 | 0.442 | 6.62 |
| bm25_opt_pairs_unified | 0.7044 | 0.7370 | 0.5482 | 0.6526 | +0.0763 (0.000 *) | +0.0217 (0.033 *) | 0.70 | 0.490 | 6.24 |
| bm25_opt_paths | 0.6885 | 0.7430 | 0.5521 | 0.6539 | +0.0823 (0.000 *) | +0.0277 (0.002 *) | 0.62 | 0.434 | 6.97 |
| bm25_slt_pairs | 0.6554 | 0.7371 | 0.5398 | 0.6395 | +0.0764 (0.000 *) | +0.0218 (0.003 *) | 0.63 | 0.407 | 7.00 |
| bm25_slt_pairs_unified | 0.6836 | 0.7342 | 0.5414 | 0.6566 | +0.0735 (0.000 *) | +0.0189 (0.016 *) | 0.70 | 0.453 | 7.24 |
| bm25_tree_pairs | 0.7063 | 0.7509 | 0.5508 | 0.6474 | +0.0903 (0.000 *) | +0.0357 (0.000 *) | 0.65 | 0.438 | 7.53 |
| bm25_tree_pairs_unified | 0.7293 | 0.7483 | 0.5529 | 0.6526 | +0.0876 (0.000 *) | +0.0330 (0.000 *) | 0.75 | 0.501 | 7.49 |
| tfidf_latex_words | 0.3284 | 0.6394 | 0.4612 | 0.6461 | −0.0212 (0.027 *) | −0.0759 (0.000 *) | 0.27 | 0.158 | 2.22 |
| tfidf_slt_symbols | 0.5677 | 0.7013 | 0.5111 | 0.6553 | +0.0406 (0.000 *) | −0.0140 (0.002 *) | 0.53 | 0.338 | 4.78 |
| tfidf_tree_pairs | 0.6732 | 0.7319 | 0.5361 | 0.6539 | +0.0713 (0.000 *) | +0.0167 (0.030 *) | 0.66 | 0.424 | 6.64 |

### What replicates on test

1. RQ1: dev-selected tree_pairs_unified is also best alone on test: 0.729 / 0.523 / 0.630 (+0.125 / +0.127 / +0.051
   vs baseline, all significant). Ordering matches dev: words collapse; symbols equal across sources (LaTeX tokens
   +0.019 n.s.); relational terms +0.05–0.09; combining trees and generalisation add more. BM25 > TF-IDF
   (tree_pairs 0.706 vs 0.673; slt_symbols 0.604 vs 0.568, p < 0.001).
2. Best BM25 alone (0.729) ≈ October reranker (0.728); above TangentCFT2ED (0.694) and approach0 manual fusion
   (0.720) on nDCG′ (significance: logs/sparse/test_headtohead.log).
3. Generalisation absorbed in fusion, more clearly than on dev: unified fuses slightly worse than exact for all three
   (SLT 0.7371 → 0.7342, OPT 0.7406 → 0.7370, tree 0.7509 → 0.7483) despite +0.011 to +0.028 alone; overlap@100 rises
   every time (0.407 → 0.453, 0.442 → 0.490, 0.438 → 0.501).
4. Complementarity shrinks as the sparse run improves: fusion adds +0.111 to the baseline, +0.019 to tree_pairs_unified.

### What does not replicate (dev-only; drop or flag)

- SLT pairs fusing better than OPT pairs (dev 0.633 vs 0.619): on test OPT is stronger alone and fused ≈ equal
  (0.741 vs 0.737).
- LaTeX tokens succeeding on different topics (dev ρ 0.54 vs 0.73): test ρ 0.60 vs 0.61. Fusion gain n.s. on both.
- only@100 falling with unified: holds for OPT (6.62 → 6.24) and tree (7.53 → 7.49), not SLT (7.00 → 7.24). Use the
  overlap rise as the consistent evidence.
- Dev-selected hybrid (tree_pairs_unified + GNN, 0.748) is just below tree_pairs + GNN (0.751) on test; report the
  dev-selected one.
- P′@10: GNN alone (0.680) beats every fusion (0.64–0.66) on test, as in October; RRF dilutes the GNN's top ranks.

### Test head-to-head (baseline = bm25_tree_pairs_unified, 0.7293 / 0.5227 / 0.6303, judged@10 0.7566)

Source: `logs/sparse/test_headtohead.log`. Δ = run − best BM25. New hybrid = rrf_bm25_tree_pairs_unified_ft_final
(0.7483 / 0.5529 / 0.6526, judged@10 0.8000), written to runs/fusion/rrf_bm25_tree_pairs_unified_ft_final_test.tsv.

| Run | nDCG′ | MAP′ | P′@10 | judged@10 | Δ nDCG′ [95% CI] (p, W/L/T) | Δ MAP′ (p) | Δ P′@10 (p) |
|---|---|---|---|---|---|---|---|
| gnn_ft_final | 0.6606 | 0.5027 | 0.6803 | 0.6158 | −0.0687 [−0.0942, −0.0434] (0.000 *, 21/54/1) | −0.0201 (0.251) | +0.0500 (0.024 *) |
| rrf_final (Oct: bm25 + GNN) | 0.7153 | 0.5170 | 0.6421 | 0.7658 | −0.0141 [−0.0382, +0.0095] (0.252, 33/43/0) | −0.0057 (0.680) | +0.0118 (0.501) |
| reranked_final (Oct) | 0.7284 | 0.5483 | 0.6750 | 0.8487 | −0.0010 [−0.0275, +0.0266] (0.948, 35/40/1) | +0.0256 (0.166) | +0.0447 (0.034 *) |
| **new hybrid** | **0.7483** | **0.5529** | 0.6526 | 0.8000 | +0.0189 [+0.0074, +0.0310] (0.001 *, 46/29/1) | +0.0302 (0.000 *) | +0.0224 (0.129) |
| TangentCFT2ED (DPRL-Task2-CFTED, auto) | 0.6941 | 0.4800 | 0.6105 | 0.9987 | −0.0352 [−0.0633, −0.0060] (0.019 *, 28/48/0) | −0.0427 (0.040 *) | −0.0197 (0.432) |
| approach0 fusion_alpha05 (manual) | 0.7203 | 0.5684 | 0.6882 | 0.9842 | −0.0090 [−0.0517, +0.0333] (0.694, 38/38/0) | +0.0457 (0.147) | +0.0579 (0.046 *) |

### New hybrid vs October systems (baseline = new hybrid)

| Run | Δ nDCG′ [95% CI] (p, W/L/T) | Δ MAP′ (p) | Δ P′@10 (p) | Δ judged@10 (p) |
|---|---|---|---|---|
| reranked_final | −0.0199 [−0.0418, +0.0012] (0.074, 30/45/1) | −0.0046 (0.774) | +0.0224 (0.261) | +0.0487 (0.007 *) |
| rrf_final | −0.0330 [−0.0521, −0.0162] (0.000 *, 24/52/0) | −0.0359 (0.001 *) | −0.0105 (0.443) | −0.0342 (0.125) |

### Observations (draft, test)

1. One BM25 index with structural preprocessing matches the October systems: = reranker on nDCG′ (p = 0.95),
   no significant difference from the old BM25 + GNN hybrid; significantly beats TangentCFT2ED on nDCG′ and MAP′.
2. Division of labour: best BM25 significantly better than the GNN on nDCG′ (+0.069, 54/21), GNN significantly better
   on P′@10 (+0.050); MAP′ n.s. (On dev, P′@10 difference was n.s.) Key "where traditional retrieval succeeds/fails" result.
3. Better preprocessing improves the hybrid: replacing the sparse side of the October fusion raises nDCG′ +0.033 and
   MAP′ +0.036 (both p ≤ 0.001). New hybrid has the highest nDCG′ of all systems compared, incl. approach0's
   manual fusion (0.720); vs reranker +0.020 (p = 0.074).
4. Caveat: published runs were pooled (judged@10 0.98–1.00) while ours were not (0.76–0.80); prime measures are the
   standard way to compare unpooled runs, but note the bias, esp. for P′@10.

### New hybrid vs published runs (baseline = new hybrid, 0.7483 / 0.5529 / 0.6526)

| Run | Δ nDCG′ [95% CI] (p, W/L/T) | Δ MAP′ (p) | Δ P′@10 (p) | Δ judged@10 (p) |
|---|---|---|---|---|
| TangentCFT2ED (auto) | −0.0542 [−0.0831, −0.0243] (0.000 *, 22/54/0) | −0.0729 (0.001 *) | −0.0421 (0.068) | +0.1987 (0.000 *) |
| approach0 fusion_alpha05 (manual) | −0.0280 [−0.0700, +0.0139] (0.198, 35/41/0) | +0.0155 (0.603) | +0.0355 (0.206) | +0.1842 (0.000 *) |

Fully automatic hybrid: significantly better than TangentCFT2ED (nDCG′, MAP′); statistically on par with the best
ARQMath-3 run (approach0, manual query-formula fixes) on all three measures.

### Extra measures, test (src.eval.extra_metrics; source logs/sparse/test_extra_metrics.log)

prime = unjudged removed (ARQMath protocol); standard = unjudged counted non-relevant (pessimistic for unpooled runs).

| Measure (prime / standard) | bm25 | tree_pairs_unified | gnn_ft_final | hybrid |
|---|---|---|---|---|
| bpref | 0.4015 | 0.5057 | 0.5021 | 0.5339 |
| nDCG@5 | 0.6565 / 0.4678 | 0.7198 / 0.6289 | 0.7569 / 0.6313 | 0.7455 / 0.6920 |
| nDCG@10 | 0.6431 / 0.4334 | 0.7000 / 0.5883 | 0.7396 / 0.5520 | 0.7159 / 0.6344 |
| nDCG@100 | 0.6070 / 0.3624 | 0.7334 / 0.4984 | 0.6638 / 0.4166 | 0.7522 / 0.5263 |
| nDCG@1000 | 0.6042 / 0.4725 | 0.7293 / 0.6216 | 0.6606 / 0.5294 | 0.7483 / 0.6480 |
| MAP@5 | 0.1094 / 0.0805 | 0.1271 / 0.1130 | 0.1514 / 0.1158 | 0.1370 / 0.1231 |
| MAP@10 | 0.1651 / 0.1079 | 0.1949 / 0.1624 | 0.2263 / 0.1596 | 0.2058 / 0.1786 |
| MAP@100 | 0.3957 / 0.1818 | 0.5227 / 0.2885 | 0.5027 / 0.2405 | 0.5529 / 0.3176 |
| MAP@1000 | 0.3959 / 0.2018 | 0.5227 / 0.3165 | 0.5027 / 0.2617 | 0.5529 / 0.3467 |
| P@5 | 0.6263 / 0.4447 | 0.6947 / 0.6000 | 0.7447 / 0.5974 | 0.7368 / 0.6737 |
| P@10 | 0.5789 / 0.3711 | 0.6303 / 0.5118 | 0.6803 / 0.4816 | 0.6526 / 0.5605 |
| P@100 | 0.2186 / 0.1243 | 0.2871 / 0.1739 | 0.2425 / 0.1342 | 0.2926 / 0.1826 |
| P@1000 | 0.0219 | 0.0287 | 0.0242 | 0.0293 |

Readings:
1. Crossover between ranks 10 and 100: the GNN leads at 5–10 (prime), BM25 + tree_pairs_unified leads at 100
   (nDCG′@100 0.733 vs 0.664; P′@100 0.287 vs 0.243). bpref level (0.506 vs 0.502).
2. The GNN's top-10 lead is not robust to unjudged handling: under standard measures BM25 leads (P@10 0.512 vs
   0.482; nDCG@10 0.588 vs 0.552). GNN judged@10 0.62 vs BM25 0.76. Bounds (corrected 2026-12-12): unjudged = non-relevant gives the lower bound,
   unjudged = relevant the upper bound (standard + share unjudged): GNN P@10 ∈ [0.48, 0.87] (0.4816 + 0.3842), BM25 ∈ [0.51, 0.76] (0.5118 + 0.2434);
   prime P′@10 (0.68 / 0.63) is an estimate inside them, not a bound. Top-10 comparison inconclusive. BM25's rank-100 advantage holds under both (standard
   nDCG@100 0.498 vs 0.417).
3. SSEmb + Approach0 (nDCG′@10 0.784) remains above all our systems on nDCG′@10 (GNN 0.740, hybrid 0.716).
Paper wording: BM25 retrieves more relevant formulas deeper in the ranking under both prime and standard evaluation;
the GNN's apparent top-10 advantage under prime measures is not robust to the treatment of unjudged formulas.

---

## Per-topic failure analysis (src.eval.failure_analysis)

Sources: `logs/sparse/failure_bm25_vs_gnn_test.log`, `failure_bm25_vs_gnn_dev.log`, `failure_preproc_test.log`.
Properties of the query formula: size = SLT nodes; variables = distinct single-letter variables; depth = OPT depth;
relevant = relevant formulas (grade ≥ 2) in the qrels. Thirds by quantile; Δ = A − B; p = paired randomisation.

### A = bm25_tree_pairs_unified vs B = fine-tuned GNN

Spearman ρ of property with per-topic Δ nDCG′:

| Property | Test ρ (p) | Dev ρ (p) |
|---|---|---|
| size | −0.16 (0.174) | +0.04 (0.761) |
| variables | −0.16 (0.156) | +0.19 (0.145) |
| depth | −0.10 (0.372) | +0.02 (0.871) |
| relevant | +0.29 (0.011 *) | −0.12 (0.389) |

Test groups (nDCG′ A / B, Δ (p), A/B wins; P′@10 A / B, Δ (p)):

| Property | Group | n | nDCG′ A / B | Δ nDCG′ (p) | W/L | P′@10 A / B | Δ P′@10 (p) |
|---|---|---|---|---|---|---|---|
| all | — | 76 | 0.729 / 0.661 | +0.069 (0.000 *) | 54/21 | 0.630 / 0.680 | −0.050 (0.024 *) |
| size | ≤ 10 | 26 | 0.692 / 0.599 | +0.093 (0.000 *) | 20/6 | 0.596 / 0.627 | −0.031 (0.434) |
| size | 10–17 | 26 | 0.757 / 0.706 | +0.051 (0.051) | 18/8 | 0.688 / 0.812 | −0.123 (0.005 *) |
| size | > 17 | 24 | 0.739 / 0.678 | +0.061 (0.009 *) | 16/7 | 0.604 / 0.596 | +0.008 (0.899) |
| variables | ≤ 2 | 41 | 0.739 / 0.654 | +0.085 (0.000 *) | 30/10 | 0.656 / 0.673 | −0.017 (0.657) |
| variables | 2–3 | 14 | 0.752 / 0.703 | +0.049 (0.155) | 7/7 | 0.521 / 0.636 | −0.114 (0.001 *) |
| variables | > 3 | 21 | 0.696 / 0.646 | +0.050 (0.044 *) | 17/4 | 0.652 / 0.724 | −0.071 (0.083) |
| depth | ≤ 3 | 27 | 0.732 / 0.672 | +0.060 (0.024 *) | 20/7 | 0.604 / 0.707 | −0.104 (0.011 *) |
| depth | 3–5 | 38 | 0.718 / 0.651 | +0.067 (0.000 *) | 25/12 | 0.618 / 0.634 | −0.016 (0.680) |
| depth | > 5 | 11 | 0.764 / 0.667 | +0.097 (0.041 *) | 9/2 | 0.736 / 0.773 | −0.036 (0.416) |
| relevant | ≤ 24 | 26 | 0.687 / 0.677 | +0.010 (0.705) | 12/13 | 0.346 / 0.458 | −0.112 (0.013 *) |
| relevant | 24–45 | 25 | 0.709 / 0.603 | +0.106 (0.000 *) | 21/4 | 0.680 / 0.672 | +0.008 (0.916) |
| relevant | > 45 | 25 | 0.793 / 0.701 | +0.092 (0.000 *) | 21/4 | 0.876 / 0.920 | −0.044 (0.186) |

Dev groups: BM25 ahead on nDCG′ in every third of every property (+0.079 to +0.157; all p < 0.05 except relevant
≤ 15, +0.087, p = 0.052). Dev all: 0.648 / 0.543, +0.105 (49/9); P′@10 0.510 / 0.522 (n.s.); no significant P′@10
difference in any dev group.

Largest differences, examples (A − B nDCG′; size/vars/depth/relevant):
- Test BM25 wins: B.342 +0.398 (25/2/7/70, nested exp/fractions), B.400 +0.333 `\left(\frac{1}{2^{n-2}}\right)^2`,
  B.395 +0.314 `f(a+b) = f(a) + f(b)`, B.377 +0.282, B.391 +0.275 (expectation inequality), B.305 +0.222 (lim floor sum).
- Test GNN wins: B.363 −0.289 (17/4/3/14, conditional probability with ∧), B.347 −0.232 `(a+b, a-b) = 1` (gcd
  notation), B.368 −0.120 (2 relevant), B.393 −0.113 (2 relevant).
- Dev BM25 wins: B.277 +0.565 `\frac{S}{n} \ge \sqrt[n]{P}`, B.241 +0.436 `n^3 +6n^2-7n`, B.211 +0.409 (deeply nested
  roots, OPT depth 17; GNN 0.000), B.255 +0.408.
- Dev GNN wins: B.245 −0.335 `f(f(z)) = \sin z` (4 relevant), B.225 −0.242 `\alpha_1+\alpha_2+\alpha_3=3` (5),
  B.223 −0.120 (6).

### A = bm25_tree_pairs_unified vs B = bm25 baseline (test)

| Property | Test ρ with Δ (p) | Groups Δ nDCG′ (low / mid / high) |
|---|---|---|
| size | +0.05 (0.649) | +0.125* / +0.105* / +0.147* |
| variables | −0.13 (0.267) | +0.144* / +0.098* / +0.105* |
| depth | +0.20 (0.091) | +0.099* / +0.135* / +0.158* |
| relevant | +0.16 (0.177) | +0.081* / +0.144* / +0.152* |

All: +0.125 (61/15), P′@10 +0.051 (p = 0.034). Examples: B.310 `\frac{4}{x}+\frac{10}{y}=1` 0.034 → 0.852;
B.333 0.204 → 1.000; B.302 0.234 → 0.812. Losses: B.393 0.771 → 0.422 (2 relevant), B.347 0.726 → 0.541,
B.361 `F(x)=\int_a^xf(t)dt` 0.955 → 0.843.

### Observations (draft)

1. BM25's nDCG′ advantage over the GNN is broad: positive in every size / variable / depth third on both splits;
   no significant, consistent relation with formula complexity (ρ changes sign between dev and test).
2. Only significant trend: number of relevant formulas, test only (ρ +0.29, p = 0.011): advantage large when many
   relevant formulas exist, absent when few (where the GNN has better P′@10, 0.458 vs 0.346). Consistent with BM25's
   rank-100 advantage (partial matching finds more), but not replicated on dev and not knowable before search.
3. Extremes are dominated by topics with few relevant formulas (high nDCG′ variance), for both systems: use them
   as illustrations only.
4. Design-tied illustrations: deep nesting (B.211, depth 17: BM25 0.409, GNN 0.000; 4 message-passing layers +
   one pooled vector vs local pair terms); long expressions with distinctive sub-expressions (B.342, B.305, B.391)
   favour BM25's partial matching; generic-looking formulas where meaning matters (B.347 gcd notation, B.245
   f(f(z)) = sin z, B.225) favour the GNN.
5. Preprocessing gains are broad (significant in every third); weak trend with depth (ρ +0.20, p = 0.091;
   +0.099 / +0.135 / +0.158), consistent with pair terms capturing nesting that symbols + bigrams cannot.

---

## TEST: pretrained GNN (gnn_best_rename04, unsupervised), 2026-12-11

Sources: `logs/sparse/test_pretrained.log`, `logs/sparse/complementarity_rename04_test.log`,
`results/complementarity_rename04_test.csv`, `logs/sparse/test_pretrained_extra.log`. Checkpoint fixed on dev in
October (step 4,000, quick dev); pretraining uses no judgments, so nothing was retrained or selected on test.
Needed torch + torch-geometric in the Ant venv, and graph_vocab.json + pretrain_graphs/ copied from mirage (the
checkpoint's vocab_path points at ~/formula-retrieval/..., symlinked on Ant).

### vs best BM25 (baseline = bm25_tree_pairs_unified, 0.7293 / 0.5227 / 0.6303, judged@10 0.7566)

| Run | nDCG′ | MAP′ | P′@10 | judged@10 | Δ nDCG′ [95% CI] (p, W/L/T) | Δ MAP′ (p) | Δ P′@10 (p) |
|---|---|---|---|---|---|---|---|
| gnn_best_rename04 (pretrained) | 0.6327 | 0.4683 | 0.6474 | 0.5895 | −0.0967 [−0.1224, −0.0709] (0.000 *, 15/61/0) | −0.0544 (0.003 *) | +0.0171 (0.483) |
| gnn_ft_final (fine-tuned) | 0.6606 | 0.5027 | 0.6803 | 0.6158 | −0.0687 [−0.0942, −0.0434] (0.000 *, 21/54/1) | −0.0201 (0.251) | +0.0500 (0.024 *) |
| bm25 (baseline) | 0.6042 | 0.3959 | 0.5789 | 0.5697 | −0.1252 [−0.1690, −0.0837] (0.000 *, 15/61/0) | −0.1268 (0.000 *) | −0.0513 (0.034 *) |

### Fused with the pretrained GNN (RRF), complementarity diagnostics

| Sparse run | Alone nDCG′ | Fused nDCG′ | Fused MAP′ | Fused P′@10 | Δ neural (p) | Δ base (p) | ρ | overlap@100 | only@100 |
|---|---|---|---|---|---|---|---|---|---|
| bm25 | 0.6042 | 0.7020 | 0.5001 | 0.6461 | +0.0693 (0.000 *) | +0.0000 (1.000) | 0.55 | 0.352 | 5.86 |
| bm25_latex_words | 0.3565 | 0.6282 | 0.4343 | 0.6263 | −0.0044 (0.702) | −0.0738 (0.000 *) | 0.28 | 0.185 | 2.41 |
| bm25_latex_tokens | 0.6226 | 0.7153 | 0.5096 | 0.6434 | +0.0826 (0.000 *) | +0.0133 (0.116) | 0.56 | 0.343 | 6.61 |
| bm25_slt_pairs | 0.6554 | 0.7266 | 0.5268 | 0.6474 | +0.0940 (0.000 *) | +0.0246 (0.002 *) | 0.62 | 0.379 | 7.57 |
| bm25_opt_pairs | 0.6939 | 0.7308 | 0.5301 | 0.6408 | +0.0981 (0.000 *) | +0.0288 (0.003 *) | 0.62 | 0.431 | 7.08 |
| bm25_opt_paths | 0.6885 | 0.7350 | 0.5393 | 0.6461 | +0.1023 (0.000 *) | +0.0330 (0.000 *) | 0.60 | 0.408 | 7.67 |
| bm25_tree_pairs | 0.7063 | 0.7422 | 0.5378 | 0.6421 | +0.1096 (0.000 *) | +0.0402 (0.000 *) | 0.63 | 0.420 | 8.11 |
| bm25_slt_pairs_unified | 0.6836 | 0.7244 | 0.5292 | 0.6500 | +0.0918 (0.000 *) | +0.0224 (0.006 *) | 0.65 | 0.424 | 7.86 |
| bm25_opt_pairs_unified | 0.7044 | 0.7263 | 0.5349 | 0.6461 | +0.0937 (0.000 *) | +0.0243 (0.027 *) | 0.69 | 0.478 | 6.67 |
| bm25_tree_pairs_unified | 0.7293 | 0.7410 | 0.5418 | 0.6474 | +0.1083 (0.000 *) | +0.0390 (0.000 *) | 0.71 | 0.479 | 8.07 |
| tfidf_latex_words | 0.3284 | 0.6168 | 0.4346 | 0.6408 | −0.0158 (0.118) | −0.0852 (0.000 *) | 0.25 | 0.165 | 2.25 |
| tfidf_slt_symbols | 0.5677 | 0.6840 | 0.4892 | 0.6434 | +0.0513 (0.000 *) | −0.0180 (0.001 *) | 0.47 | 0.326 | 5.12 |
| tfidf_tree_pairs | 0.6732 | 0.7202 | 0.5200 | 0.6526 | +0.0876 (0.000 *) | +0.0182 (0.026 *) | 0.63 | 0.397 | 7.18 |

### Extra measures, test (prime / standard)

| Measure | tree_pairs_unified | gnn pretrained | gnn fine-tuned |
|---|---|---|---|
| bpref | 0.5057 | 0.4710 | 0.5021 |
| nDCG@5 | 0.7198 / 0.6289 | 0.7566 / 0.6171 | 0.7569 / 0.6313 |
| nDCG@10 | 0.7000 / 0.5883 | 0.7210 / 0.5308 | 0.7396 / 0.5520 |
| nDCG@100 | 0.7334 / 0.4984 | 0.6359 / 0.3887 | 0.6638 / 0.4166 |
| MAP@100 | 0.5227 / 0.2885 | 0.4683 / 0.2191 | 0.5027 / 0.2405 |
| P@5 | 0.6947 / 0.6000 | 0.7342 / 0.5868 | 0.7447 / 0.5974 |
| P@10 | 0.6303 / 0.5118 | 0.6474 / 0.4500 | 0.6803 / 0.4816 |
| P@100 | 0.2871 / 0.1739 | 0.2268 / 0.1230 | 0.2425 / 0.1342 |

### Observations (test, pretrained GNN)

1. Like-for-like (no judgments on either side): best BM25 significantly beats the pretrained GNN on nDCG′ (+0.097,
   61/15) and MAP′ (+0.054); P′@10 equal (−0.017, p = 0.48). Fine-tuning narrows the gap (nDCG′ −0.069, MAP′ n.s.)
   and gives the GNN a significant P′@10 edge. Pretrained → fine-tuned: +0.028 nDCG′, +0.034 MAP′, +0.033 P′@10
   (not tested directly).
2. Generalisation absorbed without fine-tuning too: unified fuses worse than exact for all three trees (SLT
   0.7266 → 0.7244, OPT 0.7308 → 0.7263, tree 0.7422 → 0.7410), overlap@100 rises every time (0.379 → 0.424,
   0.431 → 0.478, 0.420 → 0.479). only@100 falls for OPT and tree, not SLT (7.57 → 7.86), as with the fine-tuned
   GNN. Since the pretrained model never saw judgments, the absorption comes from pretraining (variable-renaming
   views), not from supervision. Now holds on dev and test, with both GNNs.
3. Complementarity shrinks as sparse improves: fusion adds +0.098 to the baseline (0.604 → 0.702) but +0.012 to
   tree_pairs_unified (0.729 → 0.741). Best fused with pretrained: tree_pairs 0.742 (as with fine-tuned, 0.751).
4. Sparse runs add more to the pretrained GNN (Δ neural tree_pairs_unified +0.108 vs +0.088 fine-tuned); ρ and
   overlap with BM25 are lower for the pretrained model (baseline bm25 ρ 0.55 vs 0.61, overlap 0.352 vs 0.366):
   fine-tuning moves the GNN toward what BM25 finds (as on dev).
5. Same depth crossover as the fine-tuned GNN: pretrained leads at 5–10 under prime (nDCG′@10 0.721 vs 0.700), but
   under standard measures BM25 leads at 10 (P@10 0.512 vs 0.450; nDCG@10 0.588 vs 0.531); BM25 leads at 100 under
   both (nDCG′@100 0.733 vs 0.636; P′@100 0.287 vs 0.227). Pretrained judged@10 0.590.
6. nDCG′@10: pretrained 0.721, fine-tuned 0.740, SSEmb alone 0.734 (as reported), SSEmb + Approach0 0.784.

---

## Dense text (sentence transformer) as reordering, dev, 2026-12-11

Sources: `logs/sparse/dense_text_dev.log`, `logs/sparse/dense_text_dev_fused.log`. `src.baselines.dense_text`:
all-MiniLM-L6-v2 (the SSEmb text model) over thread title + ±25 tokens (formulas written as words; lowercased
tokens from context.parquet, no punctuation), cosine with the topic's text, scored only for the candidates of the
two base runs (union: 130,391 visual ids over 100 dev topics; 22 without text). Encoding took 31 s on the A5000,
context lookup 31 s. Fused with fuse.py --restrict (min-max linear, text can only reorder), weight tuned on nDCG′,
5-fold CV.

| Base + dense text (restricted) | Weight 0 | 0.25 / 0.45 / 0.60 / 0.80 / 1.00 | Best (in-sample) | 5-fold CV nDCG′ / MAP′ / P′@10 | Fold weights |
|---|---|---|---|---|---|
| tree_pairs_unified (0.6478 / 0.4045 / 0.5103) | 0.6478 | 0.6514 / 0.6584 / 0.6575 / 0.6473 / 0.6296 | 0.6584 (w 0.45; MAP′ 0.4140, P′@10 0.5172) | 0.6523 / 0.4085 / 0.5172 | 0.6, 0.45, 0.45, 0.45, 0.35 |
| tree_pairs_unified + GNN (0.6530 / 0.4218 / 0.5379) | 0.6530 | 0.6540 / 0.6584 / 0.6623 / 0.6476 / 0.6280 | 0.6623 (w 0.60; MAP′ 0.4302, P′@10 0.5448) | 0.6571 / 0.4251 / 0.5414 | 0.65, 0.6, 0.6, 0.6, 0.5 |

Compared with BM25 text restricted the same way (text_w25_words, section above):

| | CV Δ nDCG′ vs base | Fold weights | Text alone reordering the candidates (w = 1) |
|---|---|---|---|
| BM25 text, tree_pairs_unified base | −0.003 | 0.3–0.8 (unstable) | 0.600 |
| BM25 text, hybrid base | −0.003 | 0.15–0.85 (unstable) | 0.605 |
| Dense text, tree_pairs_unified base | +0.005 | 0.35–0.6 (stable) | 0.630 |
| Dense text, hybrid base | +0.004 | 0.5–0.65 (stable) | 0.628 |

Readings (dev):
1. Dense text gives a small but cross-validated gain with stable fold weights, where BM25 text gave a CV loss with
   unstable weights. Gains are small (+0.004 to +0.005 nDCG′, +0.003 to +0.004 MAP′, +0.004 to +0.007 P′@10); no
   per-topic significance test (fuse.py --cv does not write a run).
2. Dense text carries more signal than BM25 text on its own: reordering the formula candidates by text alone gives
   0.63 vs 0.60.
3. Decision (made before any test run): carry the dev-tuned weights to test once: 0.45 (tree_pairs_unified base),
   0.60 (hybrid base).

### Dense text on test (weights fixed on dev: 0.45 tree_pairs_unified base, 0.60 hybrid base)

Sources: `logs/sparse/dense_text_test.log`, `logs/sparse/dense_text_test_compare.log`. 134,281 candidates over 100
topics (17 without text). Runs: runs/fusion/tree_unified_dense_text_test.tsv, runs/fusion/hybrid_dense_text_test.tsv.

| Run (ARQMath-3) | nDCG′ | MAP′ | P′@10 | judged@10 | Δ nDCG′ [95% CI] (p, W/L/T) | Δ MAP′ (p) | Δ P′@10 (p) | Δ judged@10 (p) |
|---|---|---|---|---|---|---|---|---|
| tree_pairs_unified (base) | 0.7293 | 0.5227 | 0.6303 | 0.7566 | — | — | — | — |
| + dense text (reorder) | 0.7429 | 0.5431 | 0.6447 | 0.6895 | +0.0135 [+0.0040, +0.0265] (0.005 *, 47/28/1) | +0.0204 (0.010 *) | +0.0145 (0.355) | −0.0671 (0.000 *) |
| hybrid tree_pairs_unified + GNN (base) | 0.7483 | 0.5529 | 0.6526 | 0.8000 | — | — | — | — |
| + dense text (reorder) | 0.7554 | 0.5586 | 0.6632 | 0.7184 | +0.0071 [−0.0052, +0.0210] (0.314, 39/36/1) | +0.0057 (0.647) | +0.0105 (0.600) | −0.0816 (0.000 *) |

Readings (test):
1. Dense text significantly improves the best BM25 run (+0.014 nDCG′, +0.020 MAP′; p ≤ 0.010, survives a
   Bonferroni correction for the two tests), larger than its dev CV gain (+0.005). Sparse BM25 text never helped.
2. Once the GNN is fused in, dense text adds nothing significant (+0.007 nDCG′, p = 0.31). hybrid + dense text
   (0.755 / 0.559 / 0.663) is the highest-scoring system overall, but not significantly above the hybrid.
3. Pool-bias caveat: although no new formulas enter (reorder only), judged@10 falls significantly (−0.07 / −0.08):
   text promotes formulas from deeper in the base ranking that the pooled systems rarely ranked high. Prime
   measures score the reordering on fewer judged formulas; check with standard measures (extra_metrics).
4. Text conclusion for the paper: the representation of text matters as it does for formulas. A lexical
   (BM25) context adds no robust value; a dense sentence-transformer context, used only to reorder formula
   candidates, gives a small significant gain to sparse formula retrieval but not beyond sparse + neural fusion.

### Dense text on test: extra measures (prime / standard; source logs/sparse/dense_text_test_extra.log)

| Measure | tree_pairs_unified | + dense text | hybrid | + dense text |
|---|---|---|---|---|
| bpref | 0.5057 | 0.5292 | 0.5339 | 0.5515 |
| nDCG@5 | 0.7198 / 0.6289 | 0.7459 / 0.6293 | 0.7455 / 0.6920 | 0.7360 / 0.6261 |
| nDCG@10 | 0.7000 / 0.5883 | 0.7219 / 0.5741 | 0.7159 / 0.6344 | 0.7301 / 0.5864 |
| nDCG@100 | 0.7334 / 0.4984 | 0.7470 / 0.5024 | 0.7522 / 0.5263 | 0.7593 / 0.4972 |
| nDCG@1000 | 0.7293 / 0.6216 | 0.7429 / 0.6267 | 0.7483 / 0.6480 | 0.7554 / 0.6293 |
| MAP@100 | 0.5227 / 0.2885 | 0.5431 / 0.2897 | 0.5529 / 0.3176 | 0.5586 / 0.2795 |
| MAP@1000 | 0.5227 / 0.3165 | 0.5431 / 0.3182 | 0.5529 / 0.3467 | 0.5586 / 0.3083 |
| P@5 | 0.6947 / 0.6000 | 0.7184 / 0.5816 | 0.7368 / 0.6737 | 0.7000 / 0.5737 |
| P@10 | 0.6303 / 0.5118 | 0.6447 / 0.4855 | 0.6526 / 0.5605 | 0.6632 / 0.5079 |
| P@100 | 0.2871 / 0.1739 | 0.2871 / 0.1750 | 0.2926 / 0.1826 | 0.2926 / 0.1724 |

Readings:
1. BM25 + dense text: the full-ranking gain keeps its direction under standard measures but shrinks to almost
   nothing (nDCG@1000 +0.005, MAP@1000 +0.002, nDCG@100 +0.004 vs prime +0.014 / +0.020 / +0.014). At the top,
   standard measures drop (P@10 −0.026, nDCG@10 −0.014): text promotes formulas the pools never judged. So the
   measured gain depends mostly on prime evaluation; the true effect lies between ~0 and +0.014 nDCG.
2. Hybrid + dense text: no prime gain (n.s.) and clear standard losses (nDCG@1000 −0.019, MAP@1000 −0.038,
   P@10 −0.053). No evidence that text helps once the GNN is fused.
3. nDCG′@10 for the SSEmb comparison: BM25 + dense text 0.722, hybrid + dense text 0.730 (formula + text) vs SSEmb
   0.734 (formula + text). Our fine-tuned GNN alone (formula only) remains our best at @10: 0.740.
4. Paper statement: dense text, used only to reorder, gives a small gain to sparse formula retrieval that is
   significant under the official prime measures but largely disappears when unjudged formulas count as
   non-relevant; it adds nothing to sparse + neural fusion. Lexical BM25 text adds nothing robust at all. Text
   effects on Task 2 cannot be measured reliably with pools built from formula-only systems.

---

## Published comparison points (read from the papers, 2026-12-11)

Not significance-testable (no run files); quote "as reported".

**SSEmb** (Li & Chen, arXiv 2508.04162v2, "submitted to CIKM '25"; check the final venue before citing). ARQMath-3,
76 topics; nDCG′@10 / P′@5 / P′@10 only, unjudged removed, H+M relevant, deduplicated by visual id (same protocol
as ours). Structure: GIN graph contrastive learning on Operator Graphs (OPT with shared subtrees), augmentation
by attribute masking + substructure substitution (leaves replaced by wildcards with p1 = 0.3). Text:
Sentence-BERT (all-MiniLM-L6-v2) over the post text, truncated to 1,024 characters. Ranking: top 500,000 by
structure, then λ = 0.5 weighted cosine of structure and text (λ value given; no validation set described).

| System (ARQMath-3) | Input | nDCG′@10 | P′@5 | P′@10 |
|---|---|---|---|---|
| Tangent-S (baseline) | formula | 0.5765 | 0.5579 | 0.5105 |
| MathDowsers (best run) | formula | 0.6081 | 0.6289 | 0.5487 |
| XY-Phoc | formula | 0.6382 | 0.6316 | 0.5632 |
| TangentCFT2 | formula | 0.6211 | 0.6289 | 0.5342 |
| TangentCFT2ED | formula | 0.6868 | 0.7026 | 0.6105 |
| Approach0 (manual) | formula | 0.7511 | 0.7632 | 0.6882 |
| SSEmb StructEmb only (ablation) | formula | 0.6762 | 0.6974 | 0.6211 |
| SSEmb (structure + text) | formula + text | 0.7343 | 0.7632 | 0.6803 |
| Approach0 + SSEmb (RRF) | formula + text | 0.7837 | — | 0.7158 |
| **Ours: BM25 tree_pairs_unified** | formula | 0.7000 | 0.6947 | 0.6303 |
| **Ours: pretrained GNN** | formula | 0.7210 | 0.7342 | 0.6474 |
| **Ours: fine-tuned GNN** | formula | 0.7396 | 0.7447 | 0.6803 |
| **Ours: hybrid (BM25 + fine-tuned GNN)** | formula | 0.7159 | 0.7368 | 0.6526 |

Readings: every one of our formula-only systems is above SSEmb's formula-only StructEmb (0.676) and every
automatic formula-only ARQMath-3 run on nDCG′@10. SSEmb's text adds +0.058 nDCG′@10 (0.676 → 0.734), the opposite
of our BM25 text result: dense semantic text vs our sparse bag of words, a weaker structural base for them, and
the gain measured at @10 only. Report as a limitation / contrast, not as a contradiction we can explain.

**MathDowsers / Tangent-L** (Ng, Fraser, Kassaie & Tompa, ARQMath-2 working notes, CLEF 2021, "Dowsing for
Answers to Math Questions: Ongoing Viability of Traditional MathIR"). Tangent-L = Lucene, BM25+ over a bag of
"math tokens" capturing local characteristics of the SLT (Presentation MathML only), plus text tokens; adds
repetition tokens (pairs of repeated symbols with their SLT paths) and optional normalisation flags
(commutativity, symmetry, alternative notation, operator unification, inequality equivalence; only
commutativity used in the primary run). They note that correct handling of operator precedence "requires that
the math formulas be parsed properly", which is hard from layout-only input: no OPT terms. Parameters chosen on
ARQMath-1. Task 2 formula-centric run: average 1.16 s/query on a 4-core laptop CPU; formula index 4.7 GB (du).

| ARQMath-2 Task 2 (H+M) | nDCG′ | MAP′ | P′@10 | bpref |
|---|---|---|---|---|
| Tangent-S (baseline) | 0.492 | 0.272 | 0.419 | 0.290 |
| MathDowsers formulaBase (best automatic run) | 0.552 | 0.333 | 0.450 | 0.348 |
| Approach0 P300 (manual, best run) | 0.555 | 0.361 | 0.488 | 0.362 |
| DPRL ltrall | 0.445 | 0.216 | 0.333 | 0.228 |
| Ours (dev = ARQMath-2, 58 topics): bm25 baseline | 0.514 | 0.314 | 0.452 | — |
| Ours: bm25_slt_pairs | 0.572 | 0.358 | 0.490 | — |
| Ours: bm25_tree_pairs | 0.610 | 0.392 | 0.516 | — |
| Ours: bm25_tree_pairs_unified | 0.648 | 0.405 | 0.510 | — |

Readings: on ARQMath-2, every relational BM25 run (SLT pairs and up) is above the best automatic ARQMath-2 run,
which is itself BM25+ over SLT tokens, and above Approach0's manual run. Caveats: ARQMath-2 is our dev set
(tree_pairs_unified was selected on it, so 0.648 is optimistic; slt_pairs / tree_pairs were not selected and
are already above); their runs were pooled, ours not (judged@10 0.48–0.57), which disadvantages us.

---

## Text-context extraction

`python -m src.baselines.text extract` over Posts.V1.3.xml, 292 s with 12 workers.

| Where the representative formula was found | Visual ids | Share |
|---|---|---|
| Post body (window around the formula) | 7,869,804 | 93.5% |
| Question title (window = start of question body) | 203,895 | 2.4% |
| Neither, e.g. comment formulas (thread title only) | 341,594 | 4.1% |
| Post not found in Posts.V1.3.xml | 1,519 | 0.02% |

327,510 question titles contain formula spans.

---

## Earlier results (October, Phase 1; recorded in README)

| System | Dev nDCG′ / MAP′ / P′@10 | Test nDCG′ / MAP′ / P′@10 |
|---|---|---|
| BM25 (slt_symbols) | 0.514 / 0.314 / 0.452 | 0.604 / 0.396 / 0.579 |
| Pretrained GNN (gnn_best_rename04) | 0.528 / 0.331 / 0.486 | 0.633 / 0.468 / 0.647 (run 2026-12-11) |
| Fine-tuned GNN (dev: gnn_best_ft_pa05; test: gnn_ft_final) | 0.543 / 0.361 / 0.522 | 0.661 / 0.503 / 0.680 |
| RRF BM25 + fine-tuned GNN | 0.599 / 0.388 / 0.522 | 0.715 / 0.517 / 0.642 |
| Reranked (structural features) | CV 0.610 / 0.406 / 0.547 | 0.728 / 0.548 / 0.675 |

Test, published comparison points: TangentCFT2ED 0.694 / 0.480 / 0.611; approach0 fusion_alpha05 (manual)
0.720 / 0.568 / 0.688; Amador & Zanibbi (ICTIR 2025) 0.701 / 0.505 / 0.597; SSEmb + Approach0 nDCG′@10 0.784.

---

## Worked example, test (2026-12-12)

Source: `logs/paper/worked_example.txt` on Ant (one-off script; runs/bm25_tree_pairs_unified_test.tsv vs
runs/gnn_ft_final_test.tsv). Used for paper Table `tab:example` (illustration only, chosen to show each pattern).

| Topic | Query | Rel. | nDCG′ BM25 / GNN | P′@10 BM25 / GNN | J@10 BM25 / GNN | only@100 BM25 / GNN |
|---|---|---|---|---|---|---|
| B.342 | f(x_4)=\frac{2}{5}e^{\frac{-x}{10}}(1-e^{\frac{-x}{10}})^3 | 70 | 0.760 / 0.361 | 0.80 / 0.80 | 1.0 / 0.2 | 28 / 3 |
| B.347 | (a+b,a-b)=1 | 12 | 0.541 / 0.773 | 0.10 / 0.60 | 0.6 / 0.9 | 4 / 4 |

- B.342: BM25 top 3 = 1-e^{-x/10} (2), f_x(x)=\frac15 e^{-x/5} (3), \frac15 e^{-x/5} (3); its ranks 1, 3, 4 (relevant)
  are > 1000 in the GNN. GNN top 3 = f'(x)=2(x-1)-\frac25 e^{-x^2/10}(2+e^{-x^2/10})x (2), then two unjudged.
- B.347: GNN ranks 1–6 = the same statement with variables renamed/reordered, grades 3,3,3,2,3,3; ranks 3–6 are
  > 1000 in BM25. BM25 top 3 = exact match (3), (a+b,a-b)=(a+b-(a-b),a-b)=… (unjudged), (a+b,a-b)=4 (0).
  BM25 finds gcd forms at 28 / 31 / 66 (GNN 195 / >1000 / 602).
- Reading: B.342 = partial (subexpression) matches favor BM25, and prime P′@10 hides the GNN's unjudged top 10;
  B.347 = renaming invariance favors the GNN; generalized terms are too common (low idf) to lift renamed variants.

---

## Cost comparison (2026-12-12)

Sources on Ant: `~/formula-search/logs/paper/cost.txt` (BM25) and `~/formula-search/logs/paper/cost_gnn.txt` (GNN).
One-off timing scripts; 16-core server (torch reports 8 threads), one NVIDIA RTX A5000. Query times over all 100
ARQMath-3 topics (load_topics("test")), three passes; pass 3 (warm) reported. Both include parsing the query MathML.

| | BM25 tree_pairs_unified | Fine-tuned GNN (gnn_ft_final) |
|---|---|---|
| Build | 10.8 min (src.baselines.bm25.build, 12 workers, terms + counts + weights; 621 s counting) | corpus encoding 28,683 formulas/s → 4.9 min for 8,416,812 (500k-formula sample, batch 4096) |
| Size | 2.2 GB index (du); load 54.2 s | 4.31 GB fp16 embeddings (8,416,812 × 256); checkpoint 147 MB; graph store 3.3 GB |
| Query, pass 1 (cold) | median 627 ms, p95 1,151 ms | median 17.5 ms (one 3.9 s outlier = CUDA warm-up) |
| Query, pass 3 (warm) | median 351 ms, mean 354 ms, p95 497 ms, max 629 ms (1 CPU thread, scipy sparse) | median 17.5 ms, mean 17.6 ms, p95 18.0 ms (graph + encode + exact top-1000 on GPU) |
| Parameters | — | 12,761,602 |

Notes:
- GNN search timed with random unit vectors of the real corpus shape (search cost is value-independent): the cached
  embeddings for finetune_final are gone; only checkpoints/pretrain_rename04/best_rename04_corpus.npy exists.
- Training time not recovered: checkpoints/*/log.jsonl not found on Ant.
- BM25 is ~20× slower per query than the GNN on GPU. Likely cause (not measured): no dynamic pruning, and generalized
  terms have very long postings lists. Paper: BM25's advantages are no training data, no GPU, half the size — not speed.

### BM25 query profile (2026-12-12; `~/formula-search/logs/paper/bm25_profile.txt` on Ant)

bm25_tree_pairs_unified, 100 ARQMath-3 topics, warm pass, medians (max): term extraction 0.3 ms (0.6); column
slice/copy 132.6 ms (766.7); sparse matvec 135.9 ms (310.1); top-k (flatnonzero + argpartition over 8.4M) 91.8 ms
(123.8). Postings read per query: median 107,531,104 (max 209,856,579); distinct query terms median 70.5 (max 187).

Longest postings lists: S~u mi:VAR 7,898,802 (94% of formulas); O~u ci:VAR 7,749,708; O~u cn:NUM 5,925,932;
S~u mn:NUM 5,925,925; O times: = O~u times: 5,366,990; O eq: = O~u eq: 4,627,695; S~u mo:= = S mo:= 4,627,647.

Finding (design quirk, disclose in paper): the unified level copies every node and pair term, so terms with no
variable or number get an identical duplicate (same df) and count twice in generalized indexes. Generalization
gains therefore mix cross-renaming matches with extra weight on variable-free structure; not separated.
Ablation to separate them: add a unified copy only when the term changes (one-line change in
src/baselines/terms.py `_tree_terms`), rebuild (~11 min), rerun dev/test.
