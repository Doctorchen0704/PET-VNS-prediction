"""Compare matched atlas models and reconstruct a single PET coefficient map."""

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
import hashlib
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata
from sklearn.metrics import roc_auc_score
from threadpoolctl import threadpool_limits

from 同区及设备 import FEATURES, THALAMUS, WORKDIR, dual, matched, read_table
import scanner_solver as solver


# A high-C lasso grid point needs more iterations with the wider atlas design.
# The objective and every acceptance threshold remain those of the saved solver.
solver.MAX_POLISH = 1280
DEFAULT_MINIMIZE = solver.minimize
# These checkpoints passed the same objective, grid and fit certificates.
PRIOR_DRIVER_SHA256 = "4da3c0e3dfbc28fc0ea740644f613a9d70a4ac9b5eb01605ed23b8eb3be2cfb6"
OUT = WORKDIR.parents[1] / "17_全脑PET预测贡献"
PREFIX = "pet_supraGM__atlas_"
CORE_MODELS = ("clinical", "six_groups", "all_41", "without_thalamus")


def load_inputs():
    ids, x, y, settings, _, plans = dual.inputs()
    values, counts = (read_table(FEATURES / name) for name in
                      ("roi82.csv", "roi82_valid_voxels.csv"))
    if (len(ids) != 57 or int(y.sum()) != 32 or len(plans) != 100
            or set(values.index) != set(ids) or set(counts.index) != set(ids)
            or not values.columns.equals(counts.columns)):
        raise ValueError("Expected the frozen 57-person cohort and matching atlas tables")
    values, counts = values.loc[ids], counts.loc[ids]
    regions = tuple(col[2:] for col in values if col.startswith("L_"))
    counts_array = counts.to_numpy(float)
    if (len(regions) != 41 or set(values) != {f"{side}_{r}" for side in ("L", "R") for r in regions}
            or not np.isfinite(values.to_numpy(float)).all() or not np.isfinite(counts_array).all()
            or not np.all(counts_array > 0) or not np.all(counts_array == np.floor(counts_array))):
        raise ValueError("Expected 41 complete bilateral PET regions with positive voxel counts")
    bilateral = {PREFIX + region: matched.bilateral(values, counts, region) for region in regions}
    np.testing.assert_allclose(bilateral[PREFIX + "thalamus"], x[THALAMUS], rtol=1e-11, atol=0)
    difference = float(np.max(np.abs(bilateral[PREFIX + "thalamus"] - x[THALAMUS])))
    atlas = tuple(bilateral)
    x = x.assign(**bilateral)
    fields = {"clinical": settings.clinical, "six_groups": settings.clinical + settings.pet,
              "all_41": settings.clinical + atlas}
    fields.update({"without_" + region: settings.clinical + tuple(f for f in atlas if f != PREFIX + region)
                   for region in regions})
    settings = replace(settings, pet=atlas + settings.pet)
    for cols in fields.values():
        dual.core.validate_inputs(x, y, settings, cols)
    split = dual.engine.plan_digest(plans)
    paths = [Path(dual.__file__), Path(solver.__file__),
             Path(dual.engine.__file__), Path(dual.core.__file__), WORKDIR / "freeze_manifest.json",
             OUT.parent / "04_空间与形态/mri_acquisition_private.csv",
             FEATURES / "roi82.csv", FEATURES / "roi82_valid_voxels.csv"]
    frozen_hashes = "".join(dual.engine.digest(p) for p in paths)
    fingerprints = tuple(hashlib.sha256((split + driver + frozen_hashes).encode()).hexdigest()
                         for driver in (dual.engine.digest(__file__), PRIOR_DRIVER_SHA256))
    return ids, x, y, settings, plans, regions, fields, split, fingerprints, difference


def worker_init():
    global inputs, limits
    limits = threadpool_limits(limits=1)
    inputs = load_inputs()


def fold_path(stage, index):
    return OUT / "folds_PRIVATE" / stage / f"{index:03d}.npz"


def tighter_slsqp(fun, *args, **kwargs):
    if kwargs.get("method") == "SLSQP":
        kwargs["options"] = {**kwargs["options"], "ftol": 2e-16}
    return DEFAULT_MINIMIZE(fun, *args, **kwargs)


def verified_fit(model, x, y, fields, settings, plan):
    try:
        return dual.engine.fit_fold(model, x, y, fields, settings, plan, lambda: None), False
    except RuntimeError as error:
        if not str(error).startswith("Independent selected-fit verification failed:"):
            raise
        # Refine the independent optimizer without changing the primary fit.
        solver.minimize = tighter_slsqp
        try:
            return dual.engine.fit_fold(model, x, y, fields, settings, plan, lambda: None), True
        finally:
            solver.minimize = DEFAULT_MINIMIZE


def fit_fold(job):
    stage, index, models = job
    ids, x, y, settings, plans, regions, fields, split, signature, _ = inputs
    plan = plans[index]
    pred, choices, betas, kkt, rechecked = [], [], [], [], []
    for model in models:
        try:
            record, retried = verified_fit(model, x, y, fields[model], settings, plan)
        except (RuntimeError, ValueError) as error:
            raise RuntimeError(f"Fold {index}, model {model}: {error}") from error
        assert plan["test"] == record["test"]
        dual.core.assert_training_isolation({"plans": [plan], "audit": record["audit"],
                                             "participant_ids": ids, "model_split_digests": {model: split}})
        pred.append(record["prediction"])
        choices.append((record["selected"]["C"], record["selected"]["l1_ratio"]))
        kkt.append(max(fit["kkt_inf"] for fit in record["numerical_fits"]))
        rechecked.append(retried)
        if model == "all_41":
            dropped = record["audit"][-1]["dropped"]
            beta = dict(zip((f for f in fields[model] if f not in dropped),
                            record["numerical_fits"][-1]["coefficients"], strict=True))
            betas = [beta.get(PREFIX + region, 0.0) for region in regions]
    path = fold_path(stage, index)
    tmp = path.with_suffix(f".{os.getpid()}.tmp")
    with tmp.open("xb") as stream:
        np.savez_compressed(stream, models=models, test=plan["test"], repeat=plan["repeat"],
                            probabilities=pred, penalties=choices, beta=betas, max_kkt=kkt,
                            rechecked=rechecked, fingerprint=signature[0])
    tmp.replace(path)
    return index


def read_fold(stage, index, models, plans, signature):
    with np.load(fold_path(stage, index), allow_pickle=False) as file:
        data = {name: file[name] for name in file.files}
    plan = plans[index]
    if (data["fingerprint"].item() not in signature or tuple(data["models"]) != models
            or data["test"].tolist() != plan["test"] or data["repeat"].item() != plan["repeat"]
            or data["probabilities"].shape != (len(models), len(plan["test"]))
            or not np.all((data["probabilities"] > 0) & (data["probabilities"] < 1))):
        raise ValueError(f"Checkpoint mismatch in {stage} fold {index}")
    return data


def run_stage(stage, models, plans, signature, workers):
    fold_path(stage, 0).parent.mkdir(parents=True, exist_ok=True)
    missing = []
    for i in range(len(plans)):
        if fold_path(stage, i).is_file():
            read_fold(stage, i, models, plans, signature)
        else:
            missing.append((stage, i, models))
    done = len(plans) - len(missing)
    if missing:
        print(f"{stage}: {done}/{len(plans)} complete, {workers} workers", flush=True)
        with ProcessPoolExecutor(max_workers=workers, initializer=worker_init) as pool:
            for done, _ in enumerate(pool.map(fit_fold, missing), start=done + 1):
                if done % 10 == 0 or done == len(plans):
                    print(f"{stage}: {done}/{len(plans)} folds complete", flush=True)


def collect(stage, models, plans, signature, shape):
    pred = np.full((len(models), *shape), np.nan)
    counts = np.zeros(shape, int)
    fits = []
    for i, plan in enumerate(plans):
        fit = read_fold(stage, i, models, plans, signature)
        pred[:, plan["repeat"], plan["test"]] = fit["probabilities"]
        counts[plan["repeat"], plan["test"]] += 1
        fits.append(fit)
    assert np.all(counts == 1) and np.isfinite(pred).all()
    return dict(zip(models, pred, strict=True)), fits


def paired_arrays(prob, y):
    """Subject-paired bootstrap of saved probabilities using weighted win counts."""
    rng = np.random.default_rng(20260910)
    boot = rng.integers(0, len(y), size=(2000, len(y)))
    weights = np.vstack([np.bincount(row, minlength=len(y)) for row in boot])
    pos, neg = y == 1, y == 0
    den = weights[:, pos].sum(axis=1) * weights[:, neg].sum(axis=1)
    weights, den = weights[den > 0], den[den > 0]
    a, b = prob[:, pos, None], prob[:, None, neg]
    wins = (a > b).astype(float) + 0.5 * (a == b)
    auc = wins.mean(axis=(1, 2))
    auc_sample = np.einsum("bq,mbq->mb", weights[:, neg], weights[:, pos] @ wins) / den
    loss = (prob - y) ** 2
    brier = loss.mean(axis=1)
    brier_sample = loss @ weights.T / len(y)
    np.testing.assert_allclose(auc, [roc_auc_score(y, p) for p in prob], atol=1e-14, rtol=0)
    return auc, brier, auc_sample, brier_sample


def contrast(auc, brier, auc_sample, brier_sample, better, other):
    a_lo, a_hi = np.quantile(auc_sample[better] - auc_sample[other], (0.025, 0.975))
    b_lo, b_hi = np.quantile(brier_sample[other] - brier_sample[better], (0.025, 0.975))
    return {"delta_auc": auc[better] - auc[other], "delta_auc_lo": a_lo, "delta_auc_hi": a_hi,
            "brier_improvement": brier[other] - brier[better], "brier_lo": b_lo, "brier_hi": b_hi}


def summarize(pred, outcome):
    names = list(pred)
    stats = paired_arrays(np.stack(list(pred.values())).mean(axis=1), outcome)
    return names, stats, pd.DataFrame({"model": names, "auc": stats[0], "brier": stats[1]})


def rank_deletions(pred, regions, y):
    missing = np.stack([pred["without_" + region] for region in regions])
    # AUC is discrete for these 57 people. The tolerance protects exact ties.
    auc = np.array([[roc_auc_score(y, p) for p in split] for split in missing])
    brier = ((missing - y) ** 2).mean(axis=-1)
    return rankdata(np.round(auc, 12), axis=0, method="min"), rankdata(-brier, axis=0, method="min")


def report(data, complete):
    ids, x, y, settings, plans, regions, fields, split, signature, difference = data
    shape = (settings.repeats, len(ids))
    pred, fits = collect("core", CORE_MODELS, plans, signature, shape)
    outcome = y.to_numpy(int)
    names, stats, scores = summarize(pred, outcome)
    comparisons = pd.DataFrame([
        {"comparison": better + " vs " + other, **contrast(*stats, names.index(better), names.index(other))}
        for better, other in (("all_41", "clinical"), ("all_41", "without_thalamus"),
                              ("six_groups", "clinical"), ("all_41", "six_groups"))
    ])
    scores.to_csv(OUT / "模型指标.csv", index=False)
    comparisons.to_csv(OUT / "配对比较.csv", index=False)
    print(scores.to_string(index=False, float_format=lambda v: f"{v:.5f}"), flush=True)
    print(comparisons.to_string(index=False, float_format=lambda v: f"{v:.5f}"), flush=True)
    if not complete:
        return

    other_models = tuple("without_" + region for region in regions if region != "thalamus")
    other, other_fits = collect("remainder", other_models, plans, signature, shape)
    pred.update(other)
    names, stats, all_scores = summarize(pred, outcome)
    all_scores.to_csv(OUT / "全部模型指标.csv", index=False)
    tuning = Counter(tuple(fit["penalties"][CORE_MODELS.index("all_41")]) for fit in fits)
    c, mix = min(tuning, key=lambda pair: (-tuning[pair], *pair))
    prep = dual.core.FoldPreprocessor(fields["all_41"], settings.categories).fit(x)
    fit = solver.fit(prep.transform(x), outcome, c, mix, dual.engine.mask_for(prep))
    coefficients = dict(zip((f for f, keep in zip(prep.columns, prep.keep) if keep), fit.coef_[0], strict=True))
    beta = np.array([coefficients[PREFIX + region] for region in regions])
    outer = np.stack([fit["beta"] for fit in fits])
    rep_auc, rep_brier = rank_deletions(pred, regions, outcome)
    records = [dict(region=region, **contrast(*stats, names.index("all_41"), names.index("without_" + region)))
               for region in regions]
    table = pd.DataFrame(records)
    table["beta_full_sample"] = beta
    table["abs_beta_rank"] = rankdata(-np.abs(beta), method="min").astype(int)
    table["folds_beta_nonzero"] = (np.abs(outer) > 0).sum(axis=0)
    best = np.abs(outer).max(axis=1, keepdims=True)
    table["folds_abs_beta_largest"] = ((np.abs(outer) == best) & (best > 0)).sum(axis=0)
    table["delta_auc_rank"] = rankdata(-table["delta_auc"].round(12), method="min").astype(int)
    table["brier_improvement_rank"] = rankdata(-table["brier_improvement"], method="min").astype(int)
    table["repeats_worst_auc_after_drop"] = (rep_auc == 1).sum(axis=1)
    table["repeats_worst_brier_after_drop"] = (rep_brier == 1).sum(axis=1)
    table["median_auc_rank_across_repeats"] = np.median(rep_auc, axis=1)
    table["median_brier_rank_across_repeats"] = np.median(rep_brier, axis=1)
    table.sort_values(["brier_improvement_rank", "region"]).to_csv(OUT / "41区权重及消融.csv", index=False)
    meta = {"n": len(ids), "responders": int(y.sum()), "split_sha256": split, "checkpoint_sha256": signature,
            "atlas_thalamus_max_abs_difference": difference, "refit_C": c, "refit_l1_ratio": mix,
            "refit_penalty_count": tuning[(c, mix)], "fit_models_in_every_fold": len(names),
            "outer_folds": len(plans), "max_kkt": max(float(fit["max_kkt"].max()) for fit in fits + other_fits),
            "tighter_slsqp_checks": sum(int(fit.get("rechecked", np.array([], bool)).sum())
                                       for fit in fits + other_fits)}
    (OUT / "核对.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    print(table.loc[table["region"] == "thalamus"].to_string(index=False), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("core", "all"))
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()
    os.umask(0o077)
    with threadpool_limits(limits=1):
        data = load_inputs()
        _, _, _, _, plans, regions, _, _, signature, _ = data
        run_stage("core", CORE_MODELS, plans, signature, args.workers)
        complete = args.stage == "all"
        report(data, complete=False)
        if complete:
            remaining = tuple("without_" + region for region in regions if region != "thalamus")
            run_stage("remainder", remaining, plans, signature, args.workers)
            report(data, complete=True)


if __name__ == "__main__":
    main()
