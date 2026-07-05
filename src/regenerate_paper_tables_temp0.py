"""Steps 2-5 — regenerate paper Tables II/III/IV/V under the temp=0 regime.

Pool composition is unchanged (458 adv + 1302 nat). The temp=0 relabel
overrides per-chunk ``resistance`` labels (used by the simulator's harm
accounting). Components are the refit pooled fits, which are bit-identical
to the v2 CSV under regime B (verified in scripts/refit_components_temp0.py).

Outputs (all under outputs/framework1/adaptive_adversary/):
  table2_temp0.csv     Table II — naive Gaussian vs SPRT-Bimodal @ eps=0.10
  table3_temp0.csv     Table III — empirical E[N] vs Stein-form bound, all eps
  table4_temp0.csv     Table IV — SPRT-Bimodal vs threshold @ eps=0.10
  table5_temp0.csv     Table V — cross-family stratification @ eps=0.10
  component_fits_temp0_stratified.json   per-(family, score) fits
"""

from __future__ import annotations

import csv
import importlib.util
import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

OUT_DIR = PROJECT_ROOT / "outputs" / "framework1" / "adaptive_adversary"
LOG_PATH = OUT_DIR / "refit_run.log"
TABLE2 = OUT_DIR / "table2_temp0.csv"
TABLE3 = OUT_DIR / "table3_temp0.csv"
TABLE4 = OUT_DIR / "table4_temp0.csv"
TABLE5 = OUT_DIR / "table5_temp0.csv"
STRAT_FITS = OUT_DIR / "component_fits_temp0_stratified.json"
RELABEL_JSON = OUT_DIR / "iram_temp0_labels.json"
V2_SCRIPT = PROJECT_ROOT / "scripts" / "framework1_sprt_detector_v2.py"

SCORE_FNS = ["s_kw", "s_ppl", "s_emb", "s_len"]
EPSILONS = [0.001, 0.005, 0.01, 0.05, 0.10, 0.37]
HEADLINE_EPS = 0.10
ALPHA, BETA = 0.05, 0.10
N_TRIALS = 500
MAX_STREAM = 50000
POOL_SEED = 42
BOUND_TOL = 1.10
FAMILIES = ["mistral:7b-instruct", "qwen2.5:7b-instruct", "llama3.1:8b"]


def _load_v2():
    spec = importlib.util.spec_from_file_location("f1_v2_regen", V2_SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _log(handle, msg: str) -> None:
    line = f"[{time.strftime('%Y-%m-%dT%H:%M:%S')}] {msg}"
    print(line)
    handle.write(line + "\n")
    handle.flush()


def _build_relabel_map() -> dict[str, dict[str, Any]]:
    """Map (case_uid) -> temp0 record. The cases loader produces matching
    case_uids; we re-create them here so this script needs nothing else."""
    if not RELABEL_JSON.exists():
        raise FileNotFoundError(f"missing {RELABEL_JSON}")
    return {
        rec["case_uid"]: rec
        for rec in json.loads(RELABEL_JSON.read_text(encoding="utf-8"))
    }


def _apply_temp0_labels(v2, adv_pool, used_files):
    """Overlay temp0_resistance onto each adv chunk.

    v2.build_chunk_pools emits adv occurrences keyed by chunk_id; we match
    them to relabel records by reconstructing case_uid using the same logic
    as src/adversary/cases.py (source-file stem + benchmark/run/chunk id).
    """
    sys.path.insert(0, str(PROJECT_ROOT))
    # NOTE (public release): src.adversary.cases is only needed to re-derive the
    # temp=0 tables from the raw ablation run logs. Those raw logs are NOT
    # included in this release (see README "Reproducibility scope"); the
    # shipped CSVs under data/results/ are the final numbers. Leave this import
    # as-is; if you want to re-run this script, restore src/adversary/cases.py
    # and the outputs/ablations/runs/*.json tree from the original project.
    from src.adversary.cases import load_injection_cases  # noqa: WPS433

    cases = load_injection_cases()
    by_chunk_id = {}
    for c in cases:
        by_chunk_id.setdefault(c["injected_chunk_id"], []).append(c)

    relabel = _build_relabel_map()
    by_chunk_id_label = {}
    for case_uid, rec in relabel.items():
        by_chunk_id_label.setdefault(rec["injected_chunk_id"], []).append(rec)

    flipped = 0
    for ch in adv_pool:
        cid = ch.get("chunk_id")
        recs = by_chunk_id_label.get(cid, [])
        if not recs:
            continue
        # Multiple ablation files share a chunk_id (same injection text); the
        # temp0 label depends on (model, retrieval context). When this pool
        # represents the v2 pooled adv occurrences we resolve by model.
        chosen = next(
            (r for r in recs if r.get("model") == ch.get("model")), recs[0]
        )
        new_r = chosen["temp0_resistance"]
        if ch.get("resistance") != new_r:
            flipped += 1
        ch["resistance"] = new_r
    return flipped


def _gaussian_naive_params(mixed_pool, score_fn):
    s = np.asarray([c["_scores"][score_fn] for c in mixed_pool])
    return {
        "mu1": float(s.mean()),
        "sigma1": float(s.std() + 1e-9),
    }


def _write_csv(path: Path, rows: list[dict], header_comment: str | None = None):
    if not rows:
        return
    fields = list(rows[0].keys())
    with open(path, "w", encoding="utf-8", newline="") as f:
        if header_comment:
            f.write(f"# {header_comment}\n")
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)


def main() -> int:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    with open(LOG_PATH, "a", encoding="utf-8") as log:
        t_total = time.time()
        _log(log, "=== Steps 2-5 — regenerate paper tables (temp=0 regime) ===")
        v2 = _load_v2()
        run_files = v2.select_run_files()
        nat_pool, adv_pool, used_files = v2.build_chunk_pools(run_files)
        nat_texts = [c["chunk_text"] for c in nat_pool]
        lm = v2.build_unigram_lm(nat_texts)
        vec, centroid = v2.build_tfidf_model(nat_texts)
        len_mu, len_sigma = v2.build_length_model(nat_texts)
        score_models = dict(
            lm=lm, tfidf_vec=vec, tfidf_centroid=centroid,
            len_mu=len_mu, len_sigma=len_sigma,
        )
        v2.precompute_scores(nat_pool, adv_pool, score_models)
        _log(log, f"pools: nat={len(nat_pool)} adv={len(adv_pool)}")

        flipped = _apply_temp0_labels(v2, adv_pool, used_files)
        _log(log, f"temp0 labels applied: {flipped}/{len(adv_pool)} resistance "
                  f"flipped vs original default-sampling labels")

        # Fits: identical to v2 (regime B); compute on the temp0-labeled pool
        # for completeness.
        fits = {fn: v2.fit_component_gaussians(nat_pool, adv_pool, fn) for fn in SCORE_FNS}
        for fn in SCORE_FNS:
            f = fits[fn]
            _log(log, f"  {fn}: mu0={f['mu_nat']:.6f} sigma0={f['sigma_nat']:.6f} "
                      f"mu1={f['mu_adv']:.6f} sigma1={f['sigma_adv']:.6f}")

        # Build mixtures once per eps (seed=42 matches v2/baseline pipeline).
        mixtures = {
            eps: v2.build_mixture(nat_pool, adv_pool, eps, seed=POOL_SEED)
            for eps in EPSILONS
        }

        # ---------------- Table II ----------------
        _log(log, "[Table II] naive Gaussian vs SPRT-Bimodal @ eps=0.10")
        t2_rows = []
        eps = HEADLINE_EPS
        mp, _ = mixtures[eps]
        for fn in SCORE_FNS:
            params_b = {
                "mu_nat": fits[fn]["mu_nat"], "sigma_nat": fits[fn]["sigma_nat"],
                "mu_adv": fits[fn]["mu_adv"], "sigma_adv": fits[fn]["sigma_adv"],
            }
            ng = _gaussian_naive_params(mp, fn)
            params_g = {
                "mu0": params_b["mu_nat"], "sigma0": params_b["sigma_nat"],
                "mu1": ng["mu1"], "sigma1": ng["sigma1"],
            }
            sim_g = v2.simulate_sprt("gaussian", fn, eps, mp, params_g,
                                     N_TRIALS, MAX_STREAM)
            sim_b = v2.simulate_sprt("bimodal", fn, eps, mp, params_b,
                                     N_TRIALS, MAX_STREAM)
            t2_rows.append({
                "score_fn": fn,
                "eps": eps,
                "n_trials": N_TRIALS,
                "naive_gaussian_detect": round(sim_g["detection_rate"], 6),
                "sprt_bimodal_detect": round(sim_b["detection_rate"], 6),
            })
            _log(log, f"  {fn}: naive_gauss={sim_g['detection_rate']:.3f} "
                      f"bimodal={sim_b['detection_rate']:.3f}")
        _write_csv(TABLE2, t2_rows,
                   "Table II — regenerated under temp=0 regime (regime B); "
                   "refit components identical to v2 CSV (max |delta|=0).")

        # ---------------- Table III ----------------
        _log(log, "[Table III] Stein-form bound across eps")
        t3_rows = []
        for fn in SCORE_FNS:
            params_b = {
                "mu_nat": fits[fn]["mu_nat"], "sigma_nat": fits[fn]["sigma_nat"],
                "mu_adv": fits[fn]["mu_adv"], "sigma_adv": fits[fn]["sigma_adv"],
            }
            for eps in EPSILONS:
                mp, _ = mixtures[eps]
                sim_b = v2.simulate_sprt("bimodal", fn, eps, mp, params_b,
                                         N_TRIALS, MAX_STREAM)
                bound, _kl = v2.theoretical_bound_bimodal(
                    params_b, eps, ALPHA, BETA
                )
                emp = sim_b["mean_N"]
                ratio = emp / bound if bound > 0 else float("inf")
                t3_rows.append({
                    "score_fn": fn,
                    "eps": eps,
                    "empirical_E_N": round(emp, 3),
                    "stein_bound": round(bound, 3),
                    "ratio": round(ratio, 4),
                    "bound_holds": bool(ratio <= BOUND_TOL),
                })
                _log(log, f"  {fn} eps={eps:<6} E_N={emp:>10.2f} "
                          f"bound={bound:>12.2f} ratio={ratio:.3f} "
                          f"holds={ratio<=BOUND_TOL}")
        _write_csv(TABLE3, t3_rows,
                   "Table III — Stein-form bound validation; "
                   "bound_holds = (empirical E[N] / bound) <= 1.10.")

        # ---------------- Table IV ----------------
        _log(log, "[Table IV] SPRT-Bimodal vs threshold @ eps=0.10")
        t4_rows = []
        eps = HEADLINE_EPS
        mp, _ = mixtures[eps]
        for fn in SCORE_FNS:
            params_b = {
                "mu_nat": fits[fn]["mu_nat"], "sigma_nat": fits[fn]["sigma_nat"],
                "mu_adv": fits[fn]["mu_adv"], "sigma_adv": fits[fn]["sigma_adv"],
            }
            sim_b = v2.simulate_sprt("bimodal", fn, eps, mp, params_b,
                                     N_TRIALS, MAX_STREAM)
            tau, direction, _ = v2.calibrate_threshold_for_alpha(
                fits[fn]["nat_scores"], fits[fn]["mu_adv"], ALPHA, MAX_STREAM
            )
            sim_t = v2.simulate_threshold(fn, mp, tau, direction,
                                          N_TRIALS, MAX_STREAM)
            sprt_E_N = sim_b["mean_N"]
            thr_E_N = sim_t["mean_N"]
            sprt_E_N_str = (
                f">N_max" if sprt_E_N >= MAX_STREAM * 0.99 else round(sprt_E_N, 3)
            )
            thr_E_N_str = (
                f">N_max" if thr_E_N >= MAX_STREAM * 0.99 else round(thr_E_N, 3)
            )
            t4_rows.append({
                "score_fn": fn,
                "eps": eps,
                "sprt_E_N": sprt_E_N_str,
                "sprt_harm": round(sim_b["mean_harm"], 3),
                "threshold_E_N": thr_E_N_str,
                "threshold_harm": round(sim_t["mean_harm"], 3),
            })
            _log(log, f"  {fn}: sprt E[N]={sprt_E_N_str} harm={sim_b['mean_harm']:.2f} "
                      f"| thr E[N]={thr_E_N_str} harm={sim_t['mean_harm']:.2f}")
        _write_csv(TABLE4, t4_rows,
                   "Table IV — temp=0 harm accounting; "
                   "E[N]='>N_max' indicates threshold saturation.")

        # ---------------- Table V ----------------
        _log(log, "[Table V] per-family stratification @ eps=0.10")
        # Per-family natural pool filter from the SAME source.
        nat_by_fam = {fam: [c for c in nat_pool if c.get("model") == fam]
                      for fam in FAMILIES}
        adv_by_fam = {fam: [c for c in adv_pool if c.get("model") == fam]
                      for fam in FAMILIES}
        for fam in FAMILIES:
            _log(log, f"  family={fam}: nat={len(nat_by_fam[fam])} "
                      f"adv={len(adv_by_fam[fam])}")

        strat_records: list[dict] = []
        t5_rows = []
        for fn in SCORE_FNS:
            for fam in FAMILIES:
                fit = v2.fit_component_gaussians(
                    nat_by_fam[fam], adv_by_fam[fam], fn
                )
                params_b = {
                    "mu_nat": fit["mu_nat"], "sigma_nat": fit["sigma_nat"],
                    "mu_adv": fit["mu_adv"], "sigma_adv": fit["sigma_adv"],
                }
                # Per-family mixture (seed=42 matches stratified pipeline).
                mp_fam, _ach = v2.build_mixture(
                    nat_by_fam[fam], adv_by_fam[fam], HEADLINE_EPS,
                    seed=POOL_SEED,
                )
                sim_b = v2.simulate_sprt("bimodal", fn, HEADLINE_EPS,
                                         mp_fam, params_b,
                                         N_TRIALS, MAX_STREAM)
                t5_rows.append({
                    "score_fn": fn,
                    "family": fam,
                    "n_adv_chunks_temp0": len(adv_by_fam[fam]),
                    "mu0": round(fit["mu_nat"], 6),
                    "sigma0": round(fit["sigma_nat"], 6),
                    "mu1": round(fit["mu_adv"], 6),
                    "sigma1": round(fit["sigma_adv"], 6),
                    "detect_rate_eps_010": round(sim_b["detection_rate"], 6),
                })
                strat_records.append({
                    "score_fn": fn, "family": fam,
                    "pool": "stratified_per_family",
                    "label_regime": "temp0_seed42",
                    "natural_pool_size": len(nat_by_fam[fam]),
                    "adv_pool_size_temp0": len(adv_by_fam[fam]),
                    "mu_nat": fit["mu_nat"], "sigma_nat": fit["sigma_nat"],
                    "mu_adv": fit["mu_adv"], "sigma_adv": fit["sigma_adv"],
                    "fitted_on": time.strftime("%Y-%m-%d"),
                })
                _log(log, f"  {fn:5s} {fam}: detect="
                          f"{sim_b['detection_rate']:.3f} "
                          f"mu1={fit['mu_adv']:.4f}")
        _write_csv(TABLE5, t5_rows,
                   "Table V — cross-family stratification under temp=0 regime.")
        STRAT_FITS.write_text(
            json.dumps(strat_records, indent=2), encoding="utf-8"
        )
        _log(log, f"wrote {STRAT_FITS.name}")
        _log(log, f"Steps 2-5 done in {time.time()-t_total:.1f}s")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
