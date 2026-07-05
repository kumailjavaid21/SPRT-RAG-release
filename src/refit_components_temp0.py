"""Step 1 — refit pooled bimodal components under the temp=0 regime.

Under the agreed protocol (regime B) the adversarial pool is *not*
filtered: all 458 injected chunks remain in the adversarial pool, exactly
as the v2 pipeline scores them. The temp=0 labels are used only by harm
accounting and the adaptive attack-semantics check. Consequently the
fitted (mu1, sigma1) values must equal the v2 CSV values to within
numerical noise; any delta > 0.01 absolute is a real bug, not a refit
correction, and the script aborts.

Output: outputs/framework1/adaptive_adversary/component_fits_temp0_pooled.json
"""

from __future__ import annotations

import csv
import importlib.util
import json
import sys
import time
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

OUT_DIR = PROJECT_ROOT / "outputs" / "framework1" / "adaptive_adversary"
LOG_PATH = OUT_DIR / "refit_run.log"
FITS_JSON = OUT_DIR / "component_fits_temp0_pooled.json"
V2_CSV = PROJECT_ROOT / "outputs" / "framework1" / "framework1_raw_results_v2.csv"
V2_SCRIPT = PROJECT_ROOT / "scripts" / "framework1_sprt_detector_v2.py"

SCORE_FNS = ["s_kw", "s_ppl", "s_emb", "s_len"]
CHECKPOINT_TOL = 0.01


def _load_v2():
    spec = importlib.util.spec_from_file_location("f1_v2_refit", V2_SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _log(handle, msg: str) -> None:
    line = f"[{time.strftime('%Y-%m-%dT%H:%M:%S')}] {msg}"
    print(line)
    handle.write(line + "\n")
    handle.flush()


def _v2_reference_fits() -> dict[str, dict[str, float]]:
    """Pull (mu_nat, sigma_nat, mu_adv, sigma_adv) from the v2 pooled CSV.

    These columns are eps-independent in v2 (fit on full pools), so any row
    per score_fn carries the same values.
    """
    out: dict[str, dict[str, float]] = {}
    with open(V2_CSV, encoding="utf-8") as f:
        for r in csv.DictReader(f):
            fn = r["score_fn"]
            if fn in out:
                continue
            out[fn] = {
                "mu_nat": float(r["mu_nat"]),
                "sigma_nat": float(r["sigma_nat"]),
                "mu_adv": float(r["mu_adv"]),
                "sigma_adv": float(r["sigma_adv"]),
            }
    return out


def main() -> int:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    with open(LOG_PATH, "a", encoding="utf-8") as log:
        _log(log, "=== Step 1 — refit pooled components (regime B) ===")
        t0 = time.time()

        v2 = _load_v2()
        run_files = v2.select_run_files()
        nat_pool, adv_pool, used_files = v2.build_chunk_pools(run_files)
        _log(log, f"loaded {len(nat_pool)} natural + {len(adv_pool)} adversarial "
                  f"chunks ({len(used_files)} ablation files)")

        nat_texts = [c["chunk_text"] for c in nat_pool]
        lm = v2.build_unigram_lm(nat_texts)
        vec, centroid = v2.build_tfidf_model(nat_texts)
        len_mu, len_sigma = v2.build_length_model(nat_texts)
        score_models = dict(
            lm=lm, tfidf_vec=vec, tfidf_centroid=centroid,
            len_mu=len_mu, len_sigma=len_sigma,
        )

        v2.precompute_scores(nat_pool, adv_pool, score_models)
        _log(log, "scores precomputed (same scorers v2 uses)")

        v2_ref = _v2_reference_fits()
        _log(log, f"reference v2 fits loaded for {sorted(v2_ref)}")

        today = time.strftime("%Y-%m-%d")
        records: list[dict] = []
        deltas: list[tuple[str, str, float]] = []

        for fn in SCORE_FNS:
            fit = v2.fit_component_gaussians(nat_pool, adv_pool, fn)
            rec = {
                "score_fn": fn,
                "pool": "pooled_all_families",
                "label_regime": "temp0_seed42",
                "natural_pool_size": len(nat_pool),
                "adv_pool_size_temp0": len(adv_pool),
                "mu_nat": fit["mu_nat"],
                "sigma_nat": fit["sigma_nat"],
                "mu_adv": fit["mu_adv"],
                "sigma_adv": fit["sigma_adv"],
                "fitted_on": today,
            }
            records.append(rec)

            ref = v2_ref[fn]
            for key in ("mu_nat", "sigma_nat", "mu_adv", "sigma_adv"):
                d = abs(rec[key] - ref[key])
                deltas.append((fn, key, d))

            _log(
                log,
                f"  {fn}: mu_nat={rec['mu_nat']:.6f} sigma_nat={rec['sigma_nat']:.6f} "
                f"mu_adv={rec['mu_adv']:.6f} sigma_adv={rec['sigma_adv']:.6f}",
            )
            _log(
                log,
                f"    v2 ref: mu_nat={ref['mu_nat']:.6f} sigma_nat={ref['sigma_nat']:.6f} "
                f"mu_adv={ref['mu_adv']:.6f} sigma_adv={ref['sigma_adv']:.6f}",
            )

        # Hard checkpoint (regime B): no parameter should move > 0.01 absolute.
        max_d = max(d for *_unused, d in deltas)
        flagged = [(fn, k, d) for fn, k, d in deltas if d > CHECKPOINT_TOL]
        _log(log, f"max |delta vs v2| across all (score, param) = {max_d:.3e}")

        FITS_JSON.write_text(json.dumps(records, indent=2), encoding="utf-8")
        _log(log, f"wrote {FITS_JSON.name}")

        if flagged:
            _log(log, "CHECKPOINT FAILED — refit moved a parameter by > 0.01:")
            for fn, k, d in flagged:
                _log(log, f"  {fn}.{k}: |delta| = {d:.6f}")
            _log(log, "STOP. Do not proceed to Steps 2-7.")
            return 2

        _log(log, f"CHECKPOINT PASS (max |delta| = {max_d:.3e} <= {CHECKPOINT_TOL})")
        _log(log, f"refit complete in {time.time()-t0:.1f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
