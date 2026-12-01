"""Exploratory check of the whole-thalamus association by recorded epilepsy type."""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy.stats import t
from threadpoolctl import threadpool_limits

from 同区及设备 import design_matrices, THALAMUS
from 区域双设备定稿 import BATCH, SEED, shuffles, OUT, original


def run(output):
    frames, _, _, _, _, _, _, clinical, mri, scanner = original.inputs()
    ids = frames["PET"].index
    x = original.read_table(original.nmf_run.INPUT / "predictors.csv").loc[ids]
    y = original.read_table(original.nmf_run.INPUT / "outcomes.csv").loc[ids, "responder_12m"].to_numpy()
    assert set(clinical.epilepsy_type) == {"focal", "generalized", "combined_generalized_and_focal"}
    generalized = clinical.epilepsy_type.ne("focal").to_numpy(int)
    _, base = design_matrices(x, clinical, mri, y)
    full = np.c_[base[:, 0], y * generalized, base[:, 1:], generalized]
    assert np.linalg.matrix_rank(full) == full.shape[1]
    uptake = x[[THALAMUS]]
    outcome = uptake.iloc[:, 0].to_numpy()
    inv = np.linalg.pinv(full)
    beta = inv @ outcome
    leverage = np.einsum("ij,ji->i", full, inv)
    influence = inv * ((outcome - full @ beta) / (1 - leverage))
    df = len(y) - full.shape[1]
    critical = t.ppf(.975, df)
    sd = float(original.matched.pooled_sd(outcome[:, None], y)[0])
    rows = {}
    for name, cols in [("focal", [2]), ("includes_generalized", [1, 2]), ("interaction", [1])]:
        d = beta[cols].sum() / sd
        half = critical * np.linalg.norm(influence[cols].sum(axis=0)) / sd
        rows[name] = {"effect_pooled_sd": d, "hc3_ci95": [d - half, d + half]}
    draws, hits = 1_000_000, 0
    # Retain the response and diagnostic main effects under the no-interaction null.
    strata = np.array([f"{a}/{b}" for a, b in zip(scanner, generalized, strict=True)])
    for i in range(draws // BATCH):
        permutation = shuffles(strata, np.random.default_rng(np.random.SeedSequence([SEED, i, 2])), BATCH)
        res, _ = original.max_t_family([(uptake, "dual scanners and diagnosis", full)], y, permutation)
        hits += round(float(res.p_maxT.iloc[0]) * (BATCH + 1) - 1)
    rows["interaction"]["permutation_p"] = (hits + 1) / (draws + 1)
    counts = {key: {"n": int((generalized == g).sum()), "responders": int(y[generalized == g].sum())}
              for key, g in [("focal", 0), ("includes_generalized", 1)]}
    record = {"counts": counts, "standardization_sd": sd, "effects": rows, "df": df,
              "random_permutations": draws, "seed": SEED}
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(record, indent=2) + "\n")
    print(json.dumps(record, indent=2))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--out", type=Path, default=OUT / "诊断分组探索.json")
    with threadpool_limits(limits=1):
        run(cli.parse_args().out)
