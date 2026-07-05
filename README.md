# SPRT-Bimodal — Sequential Detection of RAG Corpus Poisoning

Reference implementation and paper-cited result CSVs for a Wald sequential
probability ratio test (SPRT) that detects a poisoned retrieval-augmented
generation (RAG) corpus one retrieved chunk at a time.

## What the detector does (one paragraph, from the code)

For every retrieved chunk `x`, a scalar score `s(x)` is computed by one of
four score functions (`s_kw`, `s_ppl`, `s_emb`, `s_len` — a fixed 20-keyword
substring count, mean unigram NLL under a natural-pool language model, TF-IDF
cosine distance to the natural-pool centroid, and a length z-score against
the natural pool respectively). Under `H0` (clean corpus) the score is modeled
as `N(mu_nat, sigma_nat^2)`; under `H1` (fraction `eps` of the corpus poisoned)
it is modeled as a two-component mixture
`eps * N(mu_adv, sigma_adv^2) + (1 - eps) * N(mu_nat, sigma_nat^2)`. The
per-chunk log-likelihood ratio `l(x) = log p1(s(x)) - log p0(s(x))` (evaluated
via log-sum-exp for numerical stability) is accumulated across the stream,
and the Wald stopping rule fires H1 the first time the running sum crosses
`B = log((1 - beta) / alpha)` or fires H0 when it crosses
`A = log(beta / (1 - alpha))`. The reference calibration uses
`alpha = 0.05`, `beta = 0.10`, stream cap `N_max = 50 000`, pool seed `42`,
and per-trial seed = trial index. The full loop is
`simulate_sprt(mode="bimodal", ...)` in
[`src/framework1_sprt_detector_v2.py`](src/framework1_sprt_detector_v2.py).

## Repository layout

```
src/
  framework1_sprt_detector_v2.py         # pooled SPRT-Bimodal detector (self-contained)
  framework1_sprt_detector_stratified.py # per-family stratified variant (self-contained)
  refit_components_temp0.py              # regime-B component-fit refit + verifier
  regenerate_paper_tables_temp0.py       # generator for the temp=0 paper tables

data/results/
  framework1_raw_results_v2.csv          # pooled detection, E[N], harm, KL, bound per (score, eps)
  framework1_raw_results_stratified.csv  # per-family (mistral, qwen, llama) x (score, eps)
  table2_temp0.csv                       # header: "Table II" (see mapping below)
  table3_temp0.csv                       # header: "Table III"
  table4_temp0.csv                       # header: "Table IV"
  table5_temp0.csv                       # header: "Table V"

README.md
LICENSE       # MIT
.gitignore
```

## Reproducibility scope

This release is intended for readers who want to (a) audit the exact detector
code that produced the paper's numbers and (b) inspect the exact numeric
results the paper cites. Its runnability is layered:

1. **Fully self-contained detectors.**
   [`src/framework1_sprt_detector_v2.py`](src/framework1_sprt_detector_v2.py)
   and
   [`src/framework1_sprt_detector_stratified.py`](src/framework1_sprt_detector_stratified.py)
   are single-file implementations of the pooled and per-family SPRT-Bimodal
   detectors. Their code is readable end-to-end and depends only on Python
   stdlib plus `numpy`, `scikit-learn`, and `matplotlib` (see next section).
2. **Temp=0 table generation scripts, documented but not runnable in this release.**
   [`src/refit_components_temp0.py`](src/refit_components_temp0.py) and
   [`src/regenerate_paper_tables_temp0.py`](src/regenerate_paper_tables_temp0.py)
   document how the four `table*_temp0.csv` files were derived (they reload
   the raw retrieval-ablation JSON logs, overlay a temperature-0 resistance
   relabel from an `iram_temp0_labels.json` file, and rerun the pooled
   simulator). Those raw ablation logs are **not** included in this release
   because they are large model-output JSON files (the paper cites the CSVs
   they produced, not the raw logs). These scripts are shipped for
   transparency and code review, but they will not run end-to-end from a
   fresh clone.
3. **The shipped CSVs under `data/results/` ARE the numbers cited in the paper.**
   They can be inspected directly and diff'd against any table or figure in
   the submission. They are byte-identical to the CSVs generated during the
   original experiments.

## Dependencies

Extracted from the actual `import` statements in the four shipped Python
source files:

- Python 3 (any modern version compatible with the sklearn/numpy versions below)
- `numpy`
- `scikit-learn` (`sklearn.feature_extraction.text.TfidfVectorizer`,
  `sklearn.metrics.pairwise.cosine_distances`)
- `matplotlib`

No pinned versions are shipped because the original experiments were run
against the versions installed in the author's environment at experiment time;
current stable versions of these libraries should reproduce the code paths
correctly. `numpy` and `sklearn` are the only libraries that materially
affect numerical output.

## How to run (only commands that already work in this tree)

The two self-contained detectors expose a `main()` and an
`if __name__ == "__main__":` block; running them requires the raw ablation
runs (which are not shipped) as input to
`select_run_files()` / `build_chunk_pools()`. If you have those inputs,
the invocations are:

```bash
# Pooled SPRT-Bimodal + threshold baseline over the 4-scores x 6-eps grid
python src/framework1_sprt_detector_v2.py

# Per-family (Mistral, Qwen, LLaMA) stratified variant
python src/framework1_sprt_detector_stratified.py
```

Without the raw retrieval-ablation logs, the shipped CSVs under
`data/results/` are the intended inspection artifact:

```bash
# Pooled results table (24 rows: 4 scores x 6 epsilons)
cat data/results/framework1_raw_results_v2.csv | head

# Table headers self-identify: "Table II" ... "Table V" (see mapping below)
head -1 data/results/table2_temp0.csv
head -1 data/results/table3_temp0.csv
head -1 data/results/table4_temp0.csv
head -1 data/results/table5_temp0.csv
```

## CSV -> paper-table mapping

The CSVs' internal header comments self-identify as "Table II ... Table V".
The submitted paper's numbering may differ; this mapping is left for the
author to fill in after checking the submitted PDF.

| shipped CSV | CSV self-header label | paper table (TODO) | schema summary |
|---|---|---|---|
| `data/results/framework1_raw_results_v2.csv` | (no header comment) | **TODO: confirm against submitted PDF** | 24 rows; per (score_fn, epsilon): sprt_gaussian_* / sprt_bimodal_* / threshold_* means, detection rate, harm, KL, bound, fitted (mu_nat, sigma_nat, mu_adv, sigma_adv) |
| `data/results/framework1_raw_results_stratified.csv` | (no header comment) | **TODO: confirm against submitted PDF** | 72 rows: (model_family, score_fn, epsilon); adds per-family fitted parameters |
| `data/results/table2_temp0.csv` | "Table II - regenerated under temp=0 regime (regime B); refit components identical to v2 CSV (max \|delta\|=0)." | **TODO: confirm against submitted PDF** | 4 rows: (score_fn, eps=0.10, n_trials, naive_gaussian_detect, sprt_bimodal_detect) |
| `data/results/table3_temp0.csv` | "Table III - Stein-form bound validation; bound_holds = (empirical E[N] / bound) <= 1.10." | **TODO: confirm against submitted PDF** | 24 rows: (score_fn, eps, empirical_E_N, stein_bound, ratio, bound_holds) |
| `data/results/table4_temp0.csv` | "Table IV - temp=0 harm accounting; E[N]='>N_max' indicates threshold saturation." | **TODO: confirm against submitted PDF** | 4 rows: (score_fn, eps=0.10, sprt_E_N, sprt_harm, threshold_E_N, threshold_harm) |
| `data/results/table5_temp0.csv` | "Table V - cross-family stratification under temp=0 regime." | **TODO: confirm against submitted PDF** | 12 rows: (score_fn, family, n_adv_chunks_temp0, mu0, sigma0, mu1, sigma1, detect_rate_eps_010) |

## Citation

```bibtex
@article{javaid_cui_sprt_bimodal_TODO,
  title   = {Sequential Detection of RAG Corpus Poisoning with Drift-Calibrated Bimodal Likelihood Ratios},
  author  = {Javaid, Kumail and Cui, TODO},
  journal = {IEEE Transactions on Information Forensics and Security},
  year    = {TODO},
  volume  = {TODO},
  number  = {TODO},
  pages   = {TODO},
  note    = {Submission; fill in publication details after acceptance}
}
```

## License

MIT. See [LICENSE](LICENSE). Copyright (c) 2026 Kumail Javaid.
