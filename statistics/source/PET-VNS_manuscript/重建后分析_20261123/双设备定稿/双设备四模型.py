"""Validate and summarize the four dual-scanner models and refit the six-region omissions."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import os
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

import 全脑PET预测贡献 as atlas
from 同区及设备 import dual, THALAMUS, STRIATUM

ROOT = atlas.OUT.parent
OUT = ROOT / "22_双设备四模型"
REDUCED = {
    "CP_without_thalamus": {THALAMUS},
    "CP_without_striatopallidal": {STRIATUM},
    "CP_without_both": {THALAMUS, STRIATUM},
}
STAGE = "six_region_omissions"


def load():
    d = atlas.load_inputs()
    settings, fields = d[3], d[6]
    for name, omit in REDUCED.items():
        assert len(omit.intersection(settings.pet)) == len(omit)
        fields[name] = tuple(f for f in fields["six_groups"] if f not in omit)
        dual.core.validate_inputs(d[1], d[2], settings, fields[name])
    return d


def init_worker(out):
    atlas.limits = threadpool_limits(limits=1)
    atlas.inputs = load()
    atlas.OUT = out


def read_two(x, y, ids, settings, plans, split):
    result = {}
    _, d_x, d_y, d_settings, cols, d_plans = dual.inputs()
    assert dual.engine.plan_digest(d_plans) == split
    for name in ("CT", "CPT"):
        local = dual.OUT / name
        fields = cols[name]
        assert d_x[list(fields)].equals(x[list(fields)]) and d_y.equals(y)
        assert settings.clinical == d_settings.clinical
        pred = np.full((settings.repeats, len(ids)), np.nan)
        coverage = np.zeros(pred.shape, dtype=int)
        audit = []
        for i, plan in enumerate(plans):
            fit = json.loads((local / f"fold_{i:03d}_PRIVATE.json").read_text())
            assert fit["test"] == plan["test"]
            pred[plan["repeat"], plan["test"]] = fit["prediction"]
            coverage[plan["repeat"], plan["test"]] += 1
            audit.extend(fit["audit"])
        assert np.all(coverage == 1) and np.isfinite(pred).all()
        saved = json.loads((local / "predictions_PRIVATE.json").read_text())
        assert saved["participant_ids"] == ids and saved["split_digest"] == split
        np.testing.assert_array_equal(pred, saved["predictions"])
        dual.core.assert_training_isolation({"plans": plans, "audit": audit, "participant_ids": ids,
                                             "model_split_digests": {name: split}})
        result[name] = pred
    return result


def main(out, workers):
    os.umask(0o077)
    out.mkdir(parents=True, exist_ok=True)
    ids, x, y, settings, plans, _, fields, split, fingerprints, _ = load()
    shape = (settings.repeats, len(ids))
    core, _ = atlas.collect("core", atlas.CORE_MODELS, plans, fingerprints, shape)
    pred = read_two(x, y, ids, settings, plans, split)
    pred = {"C": core["clinical"], "CT": pred["CT"], "CP": core["six_groups"], "CPT": pred["CPT"]}

    # Keep checkpoint validation tied to the inputs, code and omission definitions.
    from hashlib import sha256
    signature = (sha256(("".join(fingerprints) + dual.engine.digest(__file__) + repr(
        [(name, fields[name]) for name in REDUCED])).encode()).hexdigest(),)
    atlas.OUT = out
    atlas.fold_path(STAGE, 0).parent.mkdir(parents=True, exist_ok=True)
    models = tuple(REDUCED)
    remaining = []
    for i in range(len(plans)):
        if atlas.fold_path(STAGE, i).is_file():
            atlas.read_fold(STAGE, i, models, plans, signature)
        else:
            remaining.append((STAGE, i, models, signature))
    if remaining:
        with ProcessPoolExecutor(max_workers=workers, initializer=init_worker, initargs=(out,)) as executor:
            for j, _ in enumerate(executor.map(refit, remaining), start=1):
                if j % 10 == 0 or j == len(remaining):
                    print(f"Additional ablation folds {j}/{len(remaining)}", flush=True)

    reduced, fits = atlas.collect(STAGE, models, plans, signature, shape)
    fitted = {"status": "PASS", "participant_ids": ids, "predictions": pred, "split_digest": split}
    engine = dual.engine
    perf = dual.core.summarize_predictions(fitted, y, settings)
    intervals = engine.bootstrap_all(fitted, y)
    comparisons = engine.comparisons_for(perf, intervals)
    for file, value in (("predictions_PRIVATE.json", fitted), ("performance.json", perf),
                        ("conditional_intervals.json", intervals), ("paired_comparisons.json", comparisons)):
        engine.write(out / file, value, boundary=out)
    names, stats, table = atlas.summarize({"CP": pred["CP"], **reduced}, y.to_numpy(int))
    auc, brier, auc_boot, brier_boot = stats
    omissions = {
        "models": {name: {"auc": auc[i], "brier": brier[i]} for i, name in enumerate(names)},
        "comparisons": {f"CP_minus_{name}": {
            "delta_auc": auc[0] - auc[i],
            "delta_brier": brier[0] - brier[i],
            "delta_auc_conditional95": np.quantile(auc_boot[0] - auc_boot[i], [.025, .975]),
            "delta_brier_conditional95": np.quantile(brier_boot[0] - brier_boot[i], [.025, .975]),
        } for i, name in enumerate(names) if i},
        "split_digest": split, "additional_fits": 3 * len(plans),
        "high_precision_audit_retries": sum(int(f["rechecked"].sum()) for f in fits),
    }
    engine.write(out / "消融汇总.json", omissions, boundary=out)
    print(table.to_string(index=False), flush=True)


def refit(job):
    stage, i, models, signature = job
    data = atlas.inputs
    atlas.inputs = (*data[:8], signature, data[9])
    try:
        return atlas.fit_fold((stage, i, models))
    finally:
        atlas.inputs = data


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--out", type=Path, default=OUT)
    cli.add_argument("--workers", type=int, default=5)
    args = cli.parse_args()
    with threadpool_limits(limits=1):
        main(args.out.resolve(), args.workers)
