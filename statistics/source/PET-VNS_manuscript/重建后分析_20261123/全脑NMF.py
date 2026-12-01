"""Lock whole-brain NMF ranks from imaging, then test the locked scores."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from hashlib import file_digest
import importlib
import json
import sys
import warnings

import numpy as np
import pandas as pd
from scipy.optimize import nnls
from sklearn.decomposition import NMF
from sklearn.exceptions import ConvergenceWarning
from sklearn.model_selection import StratifiedShuffleSplit
from threadpoolctl import threadpool_limits

from 验收回传 import FEATURES, OLD, RUN, read_json, read_table


sys.path.insert(0, str(OLD / "脚本"))
nmf = importlib.import_module("12_NMF补充分析")
core = nmf.nmf
RESULT = RUN / "结果"
OUT = RESULT / "15_全脑NMF"
INPUT = RESULT / "02_分析输入"
MODES = {"PET": ("PET",), "T1": ("T1",), "PET_T1": ("PET", "T1")}
RANKS = tuple(range(1, 7))
N_SPLITS = 60
N_STARTS = 48
N_MASKS = 5
SEED = 52311
IMAGES = {"PET": FEATURES / "roi82.csv", "T1": RUN / "回传数据_T1_82/t1_82.csv"}
PET_DEVICES = INPUT / "metadata.csv"
MRI_DEVICES = RESULT / "04_空间与形态/mri_acquisition_private.csv"
VOLUMES = {
    "thalamus": ("thalamus",),
    "medial_temporal": ("hippocampus", "amygdala"),
    "striatopallidal": ("caudate", "putamen", "pallidum"),
}


def digest(path):
    with path.open("rb") as f:
        return file_digest(f, "sha256").hexdigest()


def frozen_files():
    paths = (*IMAGES.values(), PET_DEVICES, MRI_DEVICES, OUT / "分析方案.md")
    return {str(p.relative_to(RUN)): digest(p) for p in paths}


def image_inputs():
    frames = {name: read_table(path) for name, path in IMAGES.items()}
    pet, t1 = frames["PET"], frames["T1"]
    if pet.shape != (57, 82) or t1.shape != pet.shape or not pet.columns.is_unique:
        raise ValueError("Expected 57 patients and 82 unique anatomical columns")
    pd.testing.assert_index_equal(t1.index, pet.index)
    pd.testing.assert_index_equal(t1.columns, pet.columns)
    core.positive_matrices((pet, t1))
    coarse = nmf.aligned(read_table(FEATURES / "t1_features.csv"), t1.index)
    errors = {}
    for coarse_name, regions in VOLUMES.items():
        columns = [f"{side}_{name}" for side in ("L", "R") for name in regions]
        vals = t1[columns].sum(axis=1)
        expected = coarse[f"t1__t1_{coarse_name}_volume"]
        np.testing.assert_allclose(vals, expected, rtol=1e-9, atol=0)
        errors[coarse_name] = float((vals - expected).abs().max())
    names = [c[2:] for c in pet.columns[::2]]
    if len(set(names)) != 41 or list(pet.columns) != [f"{s}_{r}" for r in names for s in ("L", "R")]:
        raise ValueError("Expected adjacent left/right columns for 41 anatomical structures")
    scanner = nmf.aligned(read_table(PET_DEVICES, usecols=["study_id", "scanner_indicator"]), pet.index)
    mri = nmf.aligned(read_table(MRI_DEVICES, usecols=["study_id", "mri_device"]), pet.index)
    groups = scanner["scanner_indicator"].astype(str) + "/" + mri["mri_device"]
    return frames, np.array([c[2:] for c in pet.columns]), groups, errors


def make_splits(regions, devices):
    estimator = StratifiedShuffleSplit(n_splits=N_SPLITS, test_size=0.5, random_state=SEED)
    pairs = np.unique(regions)
    rng = np.random.default_rng(SEED + 1)
    splits = []
    for a, b in estimator.split(np.zeros(len(devices)), devices):
        masks = np.array([np.isin(regions, names) for names in np.array_split(rng.permutation(pairs), N_MASKS)])
        assert np.all(masks.sum(axis=0) == 1)
        splits.append((a, b, masks))
    return splits


def reconstruction(train, test, fitted, masks):
    x, z = nmf.scale(train, fitted), nmf.scale(test, fitted)
    h = fitted.loadings
    baseline = np.linalg.norm(z - x.mean(axis=0))
    reconstructed = nmf.project(z, fitted) @ h
    masked = np.empty_like(z)
    for exclude in masks:
        basis = np.ascontiguousarray(h[:, ~exclude].T)
        w = np.array([nnls(basis, row, maxiter=30 * len(h))[0] for row in z[:, ~exclude]])
        masked[:, exclude] = w @ h[:, exclude]
    return np.linalg.norm(z - reconstructed) / baseline, np.linalg.norm(z - masked) / baseline


def split_diagnostics(mode, rank, blocks, splits):
    common_scale = tuple(np.median(x, axis=0) for x in blocks)
    rows = []
    with threadpool_limits(limits=1):
        for i, (a, b, mask) in enumerate(splits):
            train, test = nmf.slice_blocks(blocks, a), nmf.slice_blocks(blocks, b)
            fa, fb = nmf.fit_basis(train, rank), nmf.fit_basis(test, rank)
            centered, raw = nmf.matched_similarity(fa, fb, common_scale)
            hide = np.tile(mask, (1, len(blocks)))
            full, masked = np.mean([reconstruction(train, test, fa, hide),
                                    reconstruction(test, train, fb, hide)], axis=0)
            rows.append({"mode": mode, "rank": rank, "split": i, "full_error": full,
                         "masked_error": masked, "weakest_centered_cosine": centered.min(),
                         "weakest_raw_cosine": raw.min(),
                         "min_converged_starts": min(fa.converged_starts, fb.converged_starts)})
    return rows


def select_ranks(rows):
    summary = rows.groupby(["mode", "rank"]).agg(
        full_error_median=("full_error", "median"),
        masked_error_median=("masked_error", "median"),
        weakest_centered_cosine_median=("weakest_centered_cosine", "median"),
        weakest_centered_cosine_p10=("weakest_centered_cosine", lambda x: x.quantile(0.10)),
        weakest_raw_cosine_median=("weakest_raw_cosine", "median"),
        min_converged_starts=("min_converged_starts", "min"),
    )
    summary["relative_masked_gain_vs_k1"] = 1 - summary["masked_error_median"] / (
        summary["masked_error_median"].xs(1, level="rank").reindex(summary.index, level="mode"))
    summary["qualifies_multicomponent"] = (
        (summary.index.get_level_values("rank") > 1)
        & summary["weakest_centered_cosine_median"].ge(0.80)
        & summary["weakest_centered_cosine_p10"].ge(0.50)
        & summary["masked_error_median"].lt(1)
        & summary["relative_masked_gain_vs_k1"].ge(0.05)
    )
    selected = {}
    for mode in MODES:
        candidates = summary.loc[mode].query("qualifies_multicomponent")["masked_error_median"]
        selected[mode] = int(candidates[candidates.le(1.02 * candidates.min())].index.min()) if len(candidates) else 1
    return summary, selected


def fit_locked(blocks, rank):
    initial = nmf.fit_basis(blocks, rank)
    x = nmf.scale(blocks, initial)
    candidates = [initial]
    for seed in range(SEED, SEED + N_STARTS):
        model = NMF(n_components=rank, init="random", solver="cd", tol=1e-5, max_iter=8000, random_state=seed)
        with warnings.catch_warnings():
            warnings.simplefilter("error", ConvergenceWarning)
            try:
                model.fit(x)
            except ConvergenceWarning:
                continue
        if np.all(model.components_.sum(axis=1) > 0):
            candidates.append(core.RegionalFactors(model, initial.scales, f"random:{seed}", 1))
    best = min(candidates, key=lambda fit: fit.model.reconstruction_err_)
    common_scale = tuple(np.median(x, axis=0) for x in blocks)
    stability = []
    for fit in candidates:
        centered, raw = nmf.matched_similarity(best, fit, common_scale)
        stability.append({"initialization": fit.winning_start,
                          "error_ratio_to_best": fit.model.reconstruction_err_ / best.model.reconstruction_err_,
                          "weakest_centered_cosine": centered.min(), "weakest_raw_cosine": raw.min()})
    return best, pd.DataFrame(stability)


def lock_scores(frames, selected):
    pet = frames["PET"]
    scores = pd.DataFrame(index=pet.index)
    loadings, restarts, score_shapes = [], [], []
    for mode, names in MODES.items():
        blocks = tuple(frames[name].to_numpy() for name in names)
        rank = selected[mode]
        fit, rest = fit_locked(blocks, rank)
        restarts.append(rest.assign(mode=mode, rank=rank))
        w = nmf.project(nmf.scale(blocks, fit), fit)
        order = np.argsort(-w.mean(axis=0), kind="stable")
        h = nmf.comparable_profiles(fit, tuple(np.median(x, axis=0) for x in blocks))
        for i, component in enumerate(order, start=1):
            name = f"{mode}_F{i}"
            scores[name] = w[:, component]
            for modality, block, profile in zip(names, blocks, h, strict=True):
                regional = profile[component]
                average = (block / np.median(block, axis=0)).mean(axis=1)
                score_shapes.append({"score": name, "modality": modality,
                                     "corr_with_mean_scaled_ROI": np.corrcoef(average, scores[name])[0, 1],
                                     "loading_cv": regional.std() / regional.mean()})
                loadings.extend({"score": name, "modality": modality, "roi": roi,
                                 "unit_sum_loading_common_scale": val, "within_modality_relative_loading": val / regional.mean()}
                                for roi, val in zip(pet.columns, regional, strict=True))
    if not np.isfinite(scores.to_numpy()).all() or scores.lt(0).any().any() or not scores.std().gt(0).all():
        raise ValueError("Locked scores must be finite, nonnegative and nonconstant")
    scores.to_csv(OUT / "成分得分_PRIVATE.csv")
    pd.DataFrame(loadings).to_csv(OUT / "成分载荷.csv", index=False)
    pd.concat(restarts, ignore_index=True).to_csv(OUT / "全队列随机初值.csv", index=False)
    pd.DataFrame(score_shapes).to_csv(OUT / "成分幅度诊断.csv", index=False)


def imaging(workers):
    lock = OUT / "选秩锁定.json"
    if lock.exists():
        raise FileExistsError(lock)
    frozen = frozen_files()
    frames, regions, devices, errors = image_inputs()
    splits = make_splits(regions, devices)
    records = []
    with ProcessPoolExecutor(max_workers=workers) as pool:
        tasks = [(mode, rank, pool.submit(split_diagnostics, mode, rank,
                                         tuple(frames[name].to_numpy() for name in names), splits))
                 for mode, names in MODES.items() for rank in RANKS]
        for mode, rank, task in tasks:
            records.extend(task.result())
            print(f"{mode} k={rank}: {N_SPLITS} split pairs complete", flush=True)
    rows = pd.DataFrame(records)
    assert len(rows) == len(MODES) * len(RANKS) * N_SPLITS and np.isfinite(rows.select_dtypes("number")).all().all()
    summary, selected = select_ranks(rows)
    rows.to_csv(OUT / "分半与留出重构逐次.csv", index=False)
    summary.to_csv(OUT / "选秩诊断.csv")
    lock_scores(frames, selected)
    assert frozen == frozen_files()
    content = {"outcomes_read": False, "n": len(devices), "regions": len(regions), "ranks_tested": RANKS,
               "selected_ranks": selected, "splits": N_SPLITS, "mask_folds": N_MASKS, "seed": SEED,
               "scanner_strata_counts": devices.value_counts().to_dict(), "t1_volume_ratio_max_abs_errors": errors,
               "inputs_sha256": frozen, "script_sha256": digest(RUN / "全脑NMF.py"),
               "scores_sha256": digest(OUT / "成分得分_PRIVATE.csv")}
    with lock.open("x", encoding="utf-8") as f:
        json.dump(content, f, indent=2, ensure_ascii=False)
        f.write("\n")
    print(summary.round(4).to_string(), flush=True)
    print(f"Locked ranks: {selected}", flush=True)


def outcomes():
    from 同区及设备 import design_matrices, matched
    from NMF方法复核 import N_WILD, wild_test

    lock = read_json(OUT / "选秩锁定.json")
    frozen_scores = OUT / "成分得分_PRIVATE.csv"
    assert lock["outcomes_read"] is False and lock["inputs_sha256"] == frozen_files()
    assert lock["script_sha256"] == digest(RUN / "全脑NMF.py")
    assert lock["scores_sha256"] == digest(frozen_scores)
    scores = read_table(frozen_scores)
    ids, columns = scores.index, list(scores)
    expected = [f"{mode}_F{i+1}" for mode in MODES for i in range(lock["selected_ranks"][mode])]
    assert columns == expected
    predictors = nmf.aligned(read_table(INPUT / "predictors.csv"), ids)
    pet = nmf.aligned(read_table(PET_DEVICES), ids)
    mri = nmf.aligned(read_table(MRI_DEVICES), ids)
    y = nmf.aligned(read_table(INPUT / "outcomes.csv"), ids)["responder_12m"].to_numpy()
    assert set(y) == {0, 1} and len(y) == 57 and int(y.sum()) == 32
    _, design = design_matrices(predictors, pet, mri, y.astype(int))
    assert np.linalg.matrix_rank(design) == design.shape[1]
    result = pd.DataFrame([{"score": key, **matched.effect(scores[key], design, y)} for key in columns])
    result["p_holm"] = nmf.holm(result["p"].to_numpy())
    w = wild_test(scores.to_numpy(), design, columns)
    np.testing.assert_allclose(result["p"], w["raw_HC3_t_p"], rtol=1e-10, atol=1e-14)
    result = result.merge(w.drop(columns=["raw_HC3_t_p"]), on="score", validate="one_to_one")
    x = scores.to_numpy()
    sse = (nmf.residual(design, x)**2).sum(axis=0)
    result["PET_device_partial_R2"] = 1 - sse / (nmf.residual(np.delete(design, -3, axis=1), x)**2).sum(axis=0)
    result["MRI_device_partial_R2"] = 1 - sse / (nmf.residual(design[:, :-2], x)**2).sum(axis=0)
    result.to_csv(OUT / "成分与应答.csv", index=False)
    audit = {"n": len(y), "responders": int(y.sum()), "regression_df": len(y) - design.shape[1],
             "holm_family_size": len(result), "wild_draws": N_WILD, "locked_ranks": lock["selected_ranks"],
             "outcomes_sha256": digest(INPUT / "outcomes.csv"), "score_sha256": digest(frozen_scores)}
    (OUT / "结局检验核对.json").write_text(json.dumps(audit, indent=2) + "\n")
    print(result.round(4).to_string(index=False), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("imaging", "outcomes"))
    parser.add_argument("--workers", type=int, default=3)
    args = parser.parse_args()
    with threadpool_limits(limits=1):
        if args.stage == "imaging":
            imaging(args.workers)
        else:
            outcomes()
