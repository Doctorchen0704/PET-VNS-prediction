"""Evaluate imaging factor stability, response associations, and nested prediction."""

import argparse
import importlib
import json

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment, nnls
from scipy.special import expit
from sklearn.metrics import brier_score_loss
from sklearn.model_selection import StratifiedShuffleSplit
from threadpoolctl import threadpool_limits


nmf = importlib.import_module("11_区域NMF")
dual = importlib.import_module("10_双设备敏感性")
solver = importlib.import_module("scanner_solver")
metrics = importlib.import_module("06_设备敏感性")
association = importlib.import_module("04_空间分布与PET_T1")

RESULT = dual.RESULT
OUT = RESULT / "11_NMF"
MODES = {"PET": ("PET",), "PET_T1": ("PET", "T1")}
RANK = 2
DIAGNOSTIC_RANKS = (1, 2, 3, 4)
HALF_SPLITS = 30
SEED = 20261117
FACTOR_FIELDS = tuple(f"factor_{i + 1}" for i in range(RANK))
THALAMUS = "pet_supraGM__vns_thalamus"


def table(path):
    data = pd.read_csv(path, dtype={"study_id": str}).set_index("study_id")
    if not data.index.is_unique:
        raise ValueError(f"Duplicate study ID in {path.name}")
    return data


def aligned(data, ids):
    if set(data.index) != set(ids):
        raise ValueError("Tables do not contain the same participants")
    return data.loc[ids]


def image_data():
    pet = table(RESULT / "01_影像特征/roi82.csv")
    t1 = aligned(table(RESULT / "04_空间与形态/t1_82_private.csv"), pet.index)
    if pet.shape != (57, 82) or not pet.columns.equals(t1.columns):
        raise ValueError("Expected 57 participants with 82 corresponding regional features")
    nmf.positive_matrices((pet, t1))
    return {"PET": pet, "T1": t1}


def fit_basis(training, rank):
    try:
        return nmf.fit_nmf(training, rank)
    except RuntimeError as exc:
        if str(exc) != "No start reached the NMF convergence criteria":
            raise
        return nmf.fit_nmf(training, rank, max_iter=32000)


def scale(blocks, fitted):
    return np.column_stack([values / feature_scale for values, feature_scale in zip(blocks, fitted.scales, strict=True)])


def project(scaled, fitted):
    # Exact non-negative least squares with fixed, unit-sum basis rows.
    basis = np.ascontiguousarray(fitted.loadings.T)
    weights = np.array([nnls(basis, row)[0] for row in scaled])
    if not np.isfinite(weights).all() or np.any(weights < 0):
        raise ValueError("Invalid fixed-basis projected weight")
    return weights


def heldout_error(training, heldout, fitted):
    a, b = scale(training, fitted), scale(heldout, fitted)
    error = b - project(b, fitted) @ fitted.loadings
    return float(np.linalg.norm(error) / np.linalg.norm(b - a.mean(axis=0)))


def comparable_profiles(fitted, reference_scales):
    # Put separately scaled factors in the same ROI units before alignment.
    weights = fitted.loadings * np.concatenate(fitted.scales) / np.concatenate(reference_scales)
    weights /= weights.sum(axis=1, keepdims=True)
    return np.split(weights, np.cumsum([len(s) for s in reference_scales])[:-1], axis=1)


def unit_rows(values):
    norm = np.linalg.norm(values, axis=1, keepdims=True)
    return values / np.maximum(norm, np.finfo(float).eps)


def matched_similarity(a, b, scales):
    left, right = (comparable_profiles(model, scales) for model in (a, b))
    centered = [
        unit_rows(np.column_stack([block - block.mean(axis=1, keepdims=True) for block in view]))
        for view in (left, right)
    ]
    profiles = [unit_rows(np.column_stack(view)) for view in (left, right)]
    signed = centered[0] @ centered[1].T
    uncentered = profiles[0] @ profiles[1].T
    row, column = linear_sum_assignment(-signed)
    return signed[row, column], uncentered[row, column]


def slice_blocks(blocks, rows):
    return tuple(block[rows] for block in blocks)


def imaging():
    frames = image_data()
    pet = frames["PET"]
    meta = aligned(table(RESULT / "02_分析输入/metadata.csv"), pet.index)
    splitter = StratifiedShuffleSplit(n_splits=HALF_SPLITS, test_size=0.5, random_state=SEED)
    splits = list(splitter.split(pet, meta["scanner_indicator"]))
    rank_rows, full_loadings, full_scores = [], [], []
    for mode, names in MODES.items():
        blocks = tuple(frames[name].to_numpy() for name in names)
        fitted = fit_basis(blocks, RANK)
        scores = project(scale(blocks, fitted), fitted)
        order = np.argsort(-scores.mean(axis=0), kind="stable")
        full_scores.append(pd.DataFrame(scores[:, order], index=pet.index, columns=[
            f"{mode}_F{i + 1}" for i in range(RANK)
        ]))
        for i, factor in enumerate(order, start=1):
            for block, name in zip(comparable_profiles(fitted, fitted.scales), names, strict=True):
                weights = block[factor]
                full_loadings.extend({
                    "mode": mode, "factor": f"F{i}", "modality": name, "roi": roi,
                    "unit_sum_loading": value, "relative_to_modality_mean": value / weights.mean(),
                } for roi, value in zip(pet.columns, weights, strict=True))
        for rank in DIAGNOSTIC_RANKS:
            for index, (first, second) in enumerate(splits, start=1):
                a, b = slice_blocks(blocks, first), slice_blocks(blocks, second)
                fa, fb = fit_basis(a, rank), fit_basis(b, rank)
                centered, raw = matched_similarity(fa, fb, fitted.scales)
                rank_rows.append({
                    "mode": mode, "rank": rank, "split": index,
                    "relative_heldout_error": np.mean([heldout_error(a, b, fa), heldout_error(b, a, fb)]),
                    "mean_centered_cosine": centered.mean(), "weakest_centered_cosine": centered.min(),
                    "mean_raw_cosine": raw.mean(), "min_converged_starts": min(fa.converged_starts, fb.converged_starts),
                })
            print(f"{mode} rank {rank}: {len(splits)} split-half pairs completed", flush=True)
    checks = pd.DataFrame(rank_rows)
    summary = checks.groupby(["mode", "rank"], as_index=False).agg(
        heldout_error_median=("relative_heldout_error", "median"),
        centered_cosine_median=("mean_centered_cosine", "median"),
        weakest_centered_cosine_median=("weakest_centered_cosine", "median"),
        weakest_centered_cosine_p10=("weakest_centered_cosine", lambda col: col.quantile(.10)),
        raw_cosine_median=("mean_raw_cosine", "median"),
        min_converged_starts=("min_converged_starts", "min"),
    )
    checks.to_csv(OUT / "split_half_diagnostics.csv", index=False)
    summary.to_csv(OUT / "rank_diagnostics.csv", index=False)
    pd.DataFrame(full_loadings).to_csv(OUT / "loadings.csv", index=False)
    pd.concat(full_scores, axis=1).to_csv(OUT / "factor_scores_PRIVATE.csv")
    print(summary.to_string(index=False), flush=True)


def holm(p):
    order = np.argsort(p)
    adjusted = np.empty(len(p))
    adjusted[order] = np.minimum(1, np.maximum.accumulate(np.asarray(p)[order] * np.arange(len(p), 0, -1)))
    return adjusted


def residual(design, values):
    return values - design @ np.linalg.lstsq(design, values, rcond=None)[0]


def outcomes():
    scores = table(OUT / "factor_scores_PRIVATE.csv")
    demographic = aligned(table(RESULT / "02_分析输入/predictors.csv"), scores.index)
    scanner = aligned(table(RESULT / "02_分析输入/metadata.csv"), scores.index)["scanner_indicator"].to_numpy(int)
    mri = aligned(table(RESULT / "04_空间与形态/mri_acquisition_private.csv"), scores.index)["mri_device"]
    y = aligned(table(RESULT / "02_分析输入/outcomes.csv"), scores.index)["responder_12m"].to_numpy(int)
    if (len(y), int(y.sum()), int(mri.eq("GE 3T").sum())) != (57, 32, 40) or set(y) != {0, 1}:
        raise ValueError("Unexpected outcome count or GE subgroup")
    clinical = np.c_[np.ones(len(y)), dual.clinical_design(demographic)]
    mri_dummies = np.column_stack([mri.eq(level).to_numpy(int) for level in dual.MRI_FIELDS.values()])
    all_devices = np.c_[clinical, scanner, mri_dummies]
    thalamus = demographic[THALAMUS].to_numpy(float)
    rows, dependence = [], []
    for name, col in scores.items():
        values = col.to_numpy(float)
        full = residual(all_devices, values)
        pet_omitted = residual(np.c_[clinical, mri_dummies], values)
        mri_omitted = residual(np.c_[clinical, scanner], values)
        dependence.append({
            "factor": name,
            "pet_partial_r2": 1 - np.dot(full, full) / np.dot(pet_omitted, pet_omitted),
            "mri_partial_r2": 1 - np.dot(full, full) / np.dot(mri_omitted, mri_omitted),
            "thalamus_partial_r": np.corrcoef(full, residual(all_devices, thalamus))[0, 1],
        })
        ge = mri.eq("GE 3T").to_numpy()
        tests = {
            "both_devices": (np.ones(len(y), dtype=bool), all_devices[:, 1:]),
            "both_devices_plus_thalamus": (np.ones(len(y), dtype=bool), np.c_[all_devices[:, 1:], thalamus]),
            "GE_3T": (ge, np.c_[clinical[:, 1:], scanner]),
        }
        for label, (mask, adjustment) in tests.items():
            x = np.c_[np.ones(mask.sum()), y[mask], adjustment[mask]]
            rows.append({"factor": name, "adjustment": label, **association.effect(values[mask], x, y[mask])})
    results = pd.DataFrame(rows)
    results["p_holm"] = results.groupby("adjustment")["p"].transform(lambda col: holm(col.to_numpy()))
    results.to_csv(OUT / "response_associations.csv", index=False)
    pd.DataFrame(dependence).to_csv(OUT / "dependence.csv", index=False)
    print(results[["factor", "adjustment", "standardized_difference", "p_holm"]].to_string(index=False), flush=True)


def prepare_partition(blocks, x, y, train, heldout, fields, settings):
    if set(train) & set(heldout):
        raise ValueError("NMF fit and held-out rows overlap")
    a, b = slice_blocks(blocks, train), slice_blocks(blocks, heldout)
    fitted = fit_basis(a, RANK)
    tx, hx = x.iloc[train].copy(), x.iloc[heldout].copy()
    tx[list(FACTOR_FIELDS)] = project(scale(a, fitted), fitted)
    hx[list(FACTOR_FIELDS)] = project(scale(b, fitted), fitted)
    prep = dual.core.FoldPreprocessor(fields, settings.categories).fit(tx)
    return (
        prep.transform(tx), np.asarray(y.iloc[train], int),
        prep.transform(hx), np.asarray(y.iloc[heldout], int),
        dual.engine.mask_for(prep), fitted.converged_starts,
    )


def nested_fold(blocks, x, y, fields, settings, plan):
    inner = [
        prepare_partition(blocks, x, y, s["train"], s["validation"], fields, settings)
        for s in plan["inner"]
    ]
    grid = []
    for c in settings.c_grid:
        for l1 in settings.l1_grid:
            errors = [
                brier_score_loss(vy, solver.fit(tx, ty, c, l1, mask).predict_proba(vx)[:, 1])
                for tx, ty, vx, vy, mask, _ in inner
            ]
            grid.append({"C": c, "l1_ratio": l1, "mean_brier": float(np.mean(errors))})
    chosen = dual.core.select_candidate(grid)
    tx, ty, ex, _, mask, starts = prepare_partition(
        blocks, x, y, plan["train"], plan["test"], fields, settings,
    )
    c, l1 = chosen["C"], chosen["l1_ratio"]
    fitted = solver.fit(tx, ty, c, l1, mask)
    prediction = fitted.predict_proba(ex)[:, 1]
    for centered in (False, True):
        # Recenter the check if SLSQP stops early. Translation changes the
        # intercept's parameterization, with the same objective and penalties.
        shift = tx.mean(axis=0) if centered else np.zeros(tx.shape[1])
        independent, check = solver.independent_slsqp(tx - shift, ty, c, l1, mask)
        comparison = expit(independent[0] + (ex - shift) @ independent[1:])
        error = float(np.max(np.abs(comparison - prediction)))
        objective_error = abs(check["objective_mean"] - fitted.numerical_["objective_mean"])
        if check["success"] and error <= 1e-5 and objective_error <= 1e-10:
            return prediction, {
                **chosen,
                "min_converged_starts": min(starts, *(record[-1] for record in inner)),
                "independent_heldout_max_abs_difference": error,
                "independent_objective_abs_difference": objective_error,
                "independent_centered_retry": centered,
            }
    raise RuntimeError(
        f"Independent logistic regression verification failed in repeat {plan['repeat']}, "
        f"fold {plan['fold']}: C={c}, l1_ratio={l1}, predicted probability difference={error:.3g}, "
        f"objective difference={objective_error:.3g}, verifier={check}"
    )


def prediction(mode):
    ids, x, y, settings, columns, plans = dual.inputs()
    inputs = image_data()
    blocks = tuple(aligned(inputs[name], ids).to_numpy() for name in MODES[mode])
    baseline = dual.read(dual.OUT / "CPT/predictions_PRIVATE.json")
    digest = dual.engine.plan_digest(plans)
    if baseline["participant_ids"] != ids or baseline["split_digest"] != digest:
        raise ValueError("CPT comparator does not match frozen folds and participants")
    oof = np.full((settings.repeats, len(ids)), np.nan)
    seen = np.zeros(oof.shape, dtype=int)
    fold_rows = []
    fields = (*columns["CPT"], *FACTOR_FIELDS)
    for i, plan in enumerate(plans, start=1):
        preds, fit = nested_fold(blocks, x, y, fields, settings, plan)
        oof[plan["repeat"], plan["test"]] = preds
        seen[plan["repeat"], plan["test"]] += 1
        fold_rows.append({"outer_fold": i, **fit})
        if i % 10 == 0:
            print(f"{mode}: {i}/{len(plans)} outer folds complete", flush=True)
    if not np.all(seen == 1) or not np.isfinite(oof).all():
        raise ValueError("Each patient needs one finite held-out prediction per repetition")
    compared = metrics.paired_row(
        mode, y.to_numpy(int), {"CT": np.asarray(baseline["predictions"]), "CPT": oof},
        stratify_outcome=False,
    )
    compared = {
        key.replace("CT_", "baseline_").replace("CPT_", "augmented_"): value
        for key, value in compared.items()
    }
    compared["rank"] = RANK
    compared["outer_folds"] = len(plans)
    pd.DataFrame([compared]).to_csv(OUT / f"{mode}_incremental_prediction.csv", index=False)
    pd.DataFrame(fold_rows).to_csv(OUT / f"{mode}_prediction_fit_checks.csv", index=False)
    (OUT / f"{mode}_predictions_PRIVATE.json").write_text(json.dumps({
        "participant_ids": ids, "predictions": oof.tolist(), "split_digest": digest,
        "rank": RANK, "foldwise_training_only": True,
    }, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps(compared, indent=2), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("imaging", "outcomes", *MODES))
    args = parser.parse_args()
    OUT.mkdir(exist_ok=True)
    with threadpool_limits(limits=1):
        if args.stage == "imaging":
            imaging()
        elif args.stage == "outcomes":
            outcomes()
        else:
            prediction(args.stage)


if __name__ == "__main__":
    main()
