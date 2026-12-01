"""Refit the whole-brain-normalized CPT model on the frozen outer folds."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

import 全脑PET预测贡献 as atlas
from 同区及设备 import FEATURES, RESULT, dual
from scanner_evaluation import paired


def initialize():
    global state, limits
    limits = threadpool_limits(1)
    ids, x, y, settings, columns, plans = dual.inputs()
    refs = [json.loads((FEATURES / f"sub-{sid}/PET/pet_features.json").read_text(encoding="utf-8"))
            ["qc"]["normalization"]["reference_means"] for sid in ids]
    factors = np.array([r["supraGM"] / r["wholeBrain"] for r in refs])
    features = list(settings.pet)
    x[features] = x[features].to_numpy() * factors[:, None]
    state = ids, x, y, settings, columns["CPT"], plans


def refit(index):
    _, x, y, settings, fields, plans = state
    model, _ = atlas.verified_fit("CPT", x, y, fields, settings, plans[index])
    assert model["test"] == plans[index]["test"]
    return model["prediction"]


def main(output, workers):
    initialize()
    ids, x, y, settings, fields, plans = state
    predictions = np.full((settings.repeats, len(ids)), np.nan)
    with ProcessPoolExecutor(max_workers=workers, initializer=initialize) as pool:
        for i, p in enumerate(pool.map(refit, range(len(plans)))):
            plan = plans[i]
            assert np.isnan(predictions[plan["repeat"], plan["test"]]).all()
            predictions[plan["repeat"], plan["test"]] = p
    assert np.isfinite(predictions).all()
    baseline = json.loads((RESULT / "22_双设备四模型/predictions_PRIVATE.json").read_text(encoding="utf-8"))
    assert ids == baseline["participant_ids"]
    metrics = paired(y.to_numpy(int), np.asarray(baseline["predictions"]["CT"]).mean(0),
                     predictions.mean(0), False)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(metrics, indent=2, allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--out", type=Path, required=True)
    cli.add_argument("--workers", type=int, default=4)
    args = cli.parse_args()
    if args.workers < 1:
        cli.error("Use a positive worker count.")
    main(args.out,args.workers)
