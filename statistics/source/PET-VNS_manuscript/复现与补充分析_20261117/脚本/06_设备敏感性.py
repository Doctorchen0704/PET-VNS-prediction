"""Refit the original two comparators in the GE subgroup and evaluate fixed predictions."""

import argparse
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from sklearn.metrics import brier_score_loss, roc_auc_score
from sklearn.model_selection import RepeatedStratifiedKFold, StratifiedKFold


WORK = Path(__file__).resolve().parents[1]
RESULT = WORK / "结果"
LIB = WORK / "输入/交接代码/步骤07_预测与作图/数值内核"
KERNEL = LIB / "STEP07_prediction_models/scanner_adjusted_four_models"
sys.path[:0] = [str(KERNEL), str(LIB / "src")]
import run_four_models as engine
from pet_vns_prediction import core, paper_settings


GROUP_RESULT = RESULT / "06_设备敏感性"
GE_WORK = GROUP_RESULT / "GE_分折及拟合"
MODELS = ("CT", "CPT")


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def write(path, record):
    with path.open("x", encoding="utf-8") as file:
        json.dump(record, file, ensure_ascii=False, indent=2, allow_nan=False)
        file.write("\n")


def prep_ge():
    GROUP_RESULT.mkdir(exist_ok=True)
    data = read(RESULT / "02_分析输入/model_input.json")
    meta = pd.read_csv(RESULT / "02_分析输入/metadata.csv", dtype={"study_id": str}).set_index("study_id")
    mri = pd.read_csv(RESULT / "04_空间与形态/mri_acquisition_private.csv", dtype={"study_id": str}).set_index("study_id")
    ids = data["study_ids"]
    if set(ids) != set(mri.index) or set(ids) != set(meta.index):
        raise ValueError("Equipment records must contain the same participants")
    indices = np.flatnonzero(mri.loc[ids, "mri_device"].eq("GE 3T").to_numpy())
    selected = [ids[i] for i in indices]
    observed = np.asarray(data["y"], int)[indices]
    scanner = meta.loc[selected, "scanner_indicator"].to_numpy(int)
    if len(indices) != 40 or observed.sum() != 21:
        raise ValueError("Unexpected GE 3T cohort")
    strata = 2 * scanner + observed
    settings = paper_settings()
    outer = RepeatedStratifiedKFold(n_splits=5, n_repeats=20, random_state=settings.seed)
    plans = []
    for serial, (train, test) in enumerate(outer.split(np.zeros(len(observed)), strata)):
        repeat, fold = divmod(serial, 5)
        seed = settings.seed + 1000 * repeat + fold + 1
        inner = StratifiedKFold(n_splits=3, shuffle=True, random_state=seed)
        pairs = [
            {"train": train[a].tolist(), "validation": train[b].tolist()}
            for a, b in inner.split(np.zeros(len(train)), strata[train])
        ]
        plans.append({
            "repeat": repeat, "fold": fold, "train": train.tolist(), "test": test.tolist(),
            "inner_seed": seed, "inner": pairs,
        })
    subset = {
        **data,
        "study_ids": selected,
        "x": [data["x"][i] for i in indices],
        "y": observed.tolist(),
        "plans": plans,
        "split_source": "New GE-only repeated nested plan, scanner by outcome stratification",
    }
    path = GROUP_RESULT / "GE_model_input_PRIVATE.json"
    equipment = GROUP_RESULT / "GE_scanner_PRIVATE.csv"
    write(path, subset)
    meta.loc[selected, ["scanner", "scanner_indicator"]].to_csv(equipment)
    engine.prepare(path, equipment, GE_WORK)
    print(f"Prepared the GE cohort and {len(plans)} shared outer splits.")


def collect_pair():
    root, ids, _, y, settings, columns, plans = engine.verify_prepared(GE_WORK)
    expected = engine.plan_digest(plans)
    pred, audit = {}, []
    for model in MODELS:
        folder = root / "models" / model
        status = read(folder / "status.json")
        if (status["status"], status["model"], status["split_digest"], status["completed_outer_splits"]) != (
            "PASS", model, expected, len(plans)
        ):
            raise ValueError(f"GE {model} requires the complete certified fits")
        result = np.full((settings.repeats, len(ids)), np.nan)
        seen = np.zeros(result.shape, dtype=int)
        for i, plan in enumerate(plans):
            path = folder / f"fold_{i:03d}_PRIVATE.json"
            if engine.digest(path) != status["fold_sha256"][i]:
                raise ValueError("A GE fit record differs from its certified contents")
            fit = read(path)
            if (fit["model"], fit["repeat"], fit["fold"], fit["test"]) != (
                model, plan["repeat"], plan["fold"], plan["test"]
            ):
                raise ValueError("GE fold assignments differ")
            probabilities = np.asarray(fit["prediction"], dtype=float)
            if not np.isfinite(probabilities).all() or np.any((probabilities < 0) | (probabilities > 1)):
                raise ValueError("Invalid held-out probabilities")
            result[plan["repeat"], plan["test"]] = probabilities
            seen[plan["repeat"], plan["test"]] += 1
            audit.extend(fit["audit"])
        if not np.all(seen == 1):
            raise ValueError("Expected each GE participant to be scored exactly once in each repetition")
        pred[model] = result
    core.assert_training_isolation({
        "plans": plans, "audit": audit, "participant_ids": ids,
        "model_split_digests": dict.fromkeys(MODELS, expected),
    })
    return ids, y.to_numpy(int), pred, expected


def paired_row(scope, y, oof, stratify_outcome):
    p, q = (oof[key].mean(axis=0) for key in MODELS)
    rng = np.random.default_rng(20260910)
    samples = []
    for _ in range(2000):
        if stratify_outcome:
            groups = (np.flatnonzero(y == 0), np.flatnonzero(y == 1))
            indices = np.concatenate([rng.choice(group, len(group), replace=True) for group in groups])
        else:
            indices = rng.integers(0, len(y), size=len(y))
        response = y[indices]
        if len(np.unique(response)) < 2:
            continue
        old, new = p[indices], q[indices]
        samples.append([
            roc_auc_score(response, new) - roc_auc_score(response, old),
            brier_score_loss(response, new) - brier_score_loss(response, old),
        ])
    interval = np.quantile(samples, [0.025, 0.975], axis=0).T
    auc_old, auc_new = roc_auc_score(y, p), roc_auc_score(y, q)
    brier_old, brier_new = brier_score_loss(y, p), brier_score_loss(y, q)
    return {
        "scope": scope, "n": len(y), "responders": int(y.sum()),
        "CT_auc": auc_old, "CPT_auc": auc_new, "delta_auc": auc_new - auc_old,
        "delta_auc_ci95_low": interval[0, 0], "delta_auc_ci95_high": interval[0, 1],
        "CT_brier": brier_old, "CPT_brier": brier_new, "delta_brier": brier_new - brier_old,
        "delta_brier_ci95_low": interval[1, 0], "delta_brier_ci95_high": interval[1, 1],
        "valid_bootstrap_draws": len(samples),
    }


def report():
    d = read(RESULT / "02_分析输入/model_input.json")
    saved = read(RESULT / "05_原四模型/02_汇总/predictions_PRIVATE.json")
    meta = pd.read_csv(RESULT / "02_分析输入/metadata.csv", dtype={"study_id": str}).set_index("study_id")
    if saved["participant_ids"] != d["study_ids"]:
        raise ValueError("Original model participants are not in analysis order")
    y = np.asarray(d["y"])
    scanner = meta.loc[d["study_ids"], "scanner"].to_numpy()
    rows = []
    for device in sorted(set(scanner)):
        member = scanner == device
        oof = {key: np.asarray(saved["predictions"][key])[:, member] for key in MODELS}
        rows.append(paired_row(device, y[member], oof, stratify_outcome=True))
    ids, gy, oof, digest = collect_pair()
    rows.append(paired_row("GE 3T re-fit", gy, oof, stratify_outcome=False))
    path = GROUP_RESULT / "设备内与GE子集_配对比较.csv"
    with path.open("x", encoding="utf-8") as file:
        pd.DataFrame(rows).to_csv(file, index=False)
    write(GROUP_RESULT / "GE_predictions_PRIVATE.json", {
        "participant_ids": ids, "predictions": {key: value.tolist() for key, value in oof.items()},
        "split_digest": digest,
    })
    print(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("prepare", "CT", "CPT", "report"))
    stage = parser.parse_args().stage
    if stage == "prepare":
        prep_ge()
    elif stage == "report":
        report()
    else:
        engine.fit_one(GE_WORK, stage, execute=True)


if __name__ == "__main__":
    main()
