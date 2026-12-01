"""Re-run the original grouped PET-scanner-stratified development draws for C and CP."""

from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from threadpoolctl import threadpool_limits

from 验收回传 import CODE, RUN, read_json
from 同区及设备 import WORKDIR, dual


STABILITY = RUN / "结果/07_原敏感性/开发稳定性"
FREEZE = CODE / "步骤06_08_09_关联与扩展/输入/draws_freeze_PRIVATE.json"
ORIGINAL = CODE / "步骤06_08_09_关联与扩展/输入/stability_fit_probabilities.npz"
MODELS = ("C", "CP")
STATE = None


def initialize():
    global STATE
    _, ids, x, y, settings, columns, _ = dual.engine.verify_prepared(WORKDIR)
    freeze = read_json(FREEZE)
    assert freeze["participant_ids"] == ids
    assert all(list(columns[model]) == freeze["model_columns"][model] for model in MODELS)
    STATE = x, y, settings, columns, freeze


def one_draw(index):
    x, y, settings, columns, freeze = STATE
    n = len(y)
    if index < 0:
        record, sample = freeze["reference_plan"], np.arange(n)
        seed = freeze["reference_inner_seed"]
    else:
        record = freeze["draws"][index]
        sample, seed = np.asarray(record["sample_rows"], int), record["inner_seed"]
        assert record["draw"] == index
    assert record["valid"]
    plan = {"repeat": 0, "fold": 0, "train": list(range(n)), "test": list(range(n, n * 2)),
            "inner_seed": seed, "inner": record["inner"]}
    for pair in plan["inner"]:
        assert not set(sample[pair["train"]]) & set(sample[pair["validation"]])
    design = pd.concat([x.iloc[sample], x])
    labels = pd.Series(np.r_[y.iloc[sample], np.zeros(n, dtype=int)], index=design.index)
    results = {}
    with threadpool_limits(limits=1):
        for model in MODELS:
            fit = dual.engine.fit_fold(model, design, labels, columns[model], settings, plan, lambda: None)
            assert fit["exact_selected_fit_repetition"] and fit["independent_selected"]["success"]
            results[model] = {"predictions": fit["prediction"], "selected": fit["selected"],
                              "max_numerical_disagreement": fit["independent_selected"]["held_out_probability_max_difference"]}
    return index, results


def summarize(rows, reference, freeze, y):
    valid = [j for j, record in enumerate(freeze["draws"]) if record["valid"]]
    assert [index for index, _ in rows] == valid
    old = np.load(ORIGINAL, allow_pickle=False)
    assert list(old["ids"]) == freeze["participant_ids"] and list(old["valid_draw_ids"]) == valid
    fits = {model: np.stack([result[model]["predictions"] for _, result in rows]) for model in MODELS}
    # The original Clinical refits provide an input and solver control independent of PET.
    clinical_max_difference = float(np.max(np.abs(fits["C"] - old["C"])))
    assert clinical_max_difference < 1e-9
    result = {"draws": len(freeze["draws"]), "valid": len(valid), "nonestimable": len(freeze["draws"]) - len(valid),
              "clinical_probability_max_abs_change": clinical_max_difference,
              "freeze_sha256": sha256(FREEZE.read_bytes()).hexdigest(), "models": {}}
    np.savez_compressed(STABILITY / "开发稳定性_PRIVATE.npz",
                        ids=np.asarray(freeze["participant_ids"]), valid_draw_ids=valid, **fits)
    for model, probabilities in fits.items():
        percentiles = np.quantile(probabilities, [.025, .5, .975], axis=0)
        fixed = reference[model]["predictions"]
        apparent_auc = roc_auc_score(y, fixed)
        apparent_brier = np.mean((fixed - y)**2)
        auc_optimism, brier_optimism = [], []
        for j, p in zip(valid, probabilities, strict=True):
            train = np.asarray(freeze["draws"][j]["sample_rows"], dtype=int)
            auc_optimism.append(roc_auc_score(y[train], p[train]) - roc_auc_score(y, p))
            brier_optimism.append(np.mean((y - p)**2) - np.mean((y[train] - p[train])**2))
        result["models"][model] = {
            "per_patient_median_95_percentile_width": float(np.median(percentiles[2] - percentiles[0])),
            "optimism_corrected_apparent_auc": apparent_auc - float(np.mean(auc_optimism)),
            "optimism_corrected_apparent_brier": apparent_brier + float(np.mean(brier_optimism)),
            "max_selected_fit_probability_disagreement": max(row[model]["max_numerical_disagreement"] for _, row in rows),
        }
    dual.engine.write(STABILITY / "开发稳定性.json", result, boundary=STABILITY)
    print(result, flush=True)


def main():
    initialize()
    _, y, _, _, freeze = STATE
    STABILITY.mkdir(parents=True, exist_ok=False)
    valid = [j for j, record in enumerate(freeze["draws"]) if record["valid"]]
    with ProcessPoolExecutor(max_workers=4, initializer=initialize) as workers:
        jobs = workers.map(one_draw, [-1, *valid])
        _, reference = next(jobs)
        rows = []
        for j, fit in enumerate(jobs, start=1):
            rows.append(fit)
            if j % 100 == 0:
                print(f"Development refit: {j}/{len(valid)} valid draws.", flush=True)
    summarize(rows, reference, freeze, y.to_numpy())


if __name__ == "__main__":
    main()
