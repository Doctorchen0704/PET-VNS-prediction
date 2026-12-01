"""Repeat matched anatomy and device analyses using the received FreeSurfer measurements."""

import argparse
import importlib
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from 验收回传 import OLD, RUN, FEATURES, read_json, read_table


RESULT = RUN / "结果"
INPUT = RESULT / "02_分析输入"
sys.path.insert(0, str(OLD / "脚本"))
matched = importlib.import_module("04_空间分布与PET_T1")
ge = importlib.import_module("06_设备敏感性")
dual = importlib.import_module("10_双设备敏感性")
from pet_vns_prediction import validation

ge.RESULT = dual.RESULT = RESULT
ge.GROUP_RESULT = RESULT / "06_设备敏感性"
ge.GE_WORK = ge.GROUP_RESULT / "GE_分折及拟合"
dual.OUT = RESULT / "10_双设备敏感性"
ABLATION = RESULT / "07_原敏感性"
WORKDIR = RESULT / "05_原四模型/01_准备及拟合"
THALAMUS = "pet_supraGM__vns_thalamus"
STRIATUM = "pet_supraGM__vns_striatopallidal"


def acquisition(ids):
    rows = []
    for sid in ids:
        paths = list((OLD / "输入/BIDS" / f"sub-{sid}" / "anat").glob("*_T1w.json"))
        if len(paths) != 1:
            raise ValueError("Expected one original T1 acquisition record per patient")
        info = read_json(paths[0])
        platform = " ".join(info["ManufacturersModelName"].split())
        rows.append({"study_id": sid, "mri_device": matched.MRI_LABELS[platform],
                     "field_strength_t": info["MagneticFieldStrength"]})
    mri = pd.DataFrame(rows).set_index("study_id")
    previous = read_table(OLD / "结果/04_空间与形态/mri_acquisition_private.csv")
    pd.testing.assert_frame_equal(mri, previous.loc[ids, list(mri)])
    return mri


def design_matrices(x, metadata, mri, y):
    base = np.c_[np.ones(len(y)), y, matched.clinical_design(x), metadata["scanner_indicator"]]
    joint = np.c_[base, mri["mri_device"].eq("Philips 3T"), mri["mri_device"].eq("UIH 5T")]
    return base, joint


def matched_regions(x, meta, mri, y, joint, output):
    rois = read_table(FEATURES / "roi82.csv").loc[x.index]
    counts = read_table(FEATURES / "roi82_valid_voxels.csv").loc[x.index]
    weights = counts[["L_thalamus", "R_thalamus"]]
    pet_thalamus = matched.bilateral(rois, counts, "thalamus")
    np.testing.assert_allclose(pet_thalamus, x[THALAMUS], rtol=1e-11, atol=0)
    assert weights.gt(0).all().all()
    # The new six-feature T1 file includes the sum of caudate, putamen and
    # pallidum. Use precisely those nodes for the corresponding PET estimate.
    striatal_nodes = ("caudate", "putamen", "pallidum")
    pet3 = np.mean([matched.bilateral(rois, counts, node) for node in striatal_nodes], axis=0)
    pet = [pet_thalamus, pet3]
    t1 = [x["t1__t1_thalamus_volume"], x["t1__t1_striatopallidal_volume"]]
    groups = np.array([f"{p}/{m}/{z}" for p, m, z in zip(meta["scanner"], mri["mri_device"], y, strict=True)])
    intervals, draws = matched.paired_modality_intervals(np.column_stack(pet + t1), joint, y, groups)
    rows = []
    for i, label in enumerate(("Thalamus", "Caudate + putamen + pallidum")):
        effects = {name: matched.effect(v[i], joint, y) for name, v in (("PET", pet), ("T1", t1))}
        rows.append({
            "region": label, **{f"{modality}_{k}": val for modality in effects for k, val in effects[modality].items()},
            "PET_minus_T1_standardized_difference": effects["PET"]["standardized_difference"] - effects["T1"]["standardized_difference"],
            "paired_ci95_low": intervals[i, 0], "paired_ci95_high": intervals[i, 1],
            "valid_bootstrap_draws": draws,
        })
    pd.DataFrame(rows).to_csv(output / "同区PET_T1.csv", index=False)


def prepare():
    x = read_table(INPUT / "predictors.csv")
    meta = read_table(INPUT / "metadata.csv").loc[x.index]
    y = read_table(INPUT / "outcomes.csv").loc[x.index, "responder_12m"].to_numpy(int)
    mri = acquisition(x.index)
    base, joint = design_matrices(x, meta, mri, y)
    output = RESULT / "04_空间与形态"
    output.mkdir(exist_ok=True)
    mri.to_csv(output / "mri_acquisition_private.csv")
    matched_regions(x, meta, mri, y, joint, output)
    is_ge = mri["mri_device"].eq("GE 3T").to_numpy()
    rows = [
        {"cohort": label, "region": region, **matched.effect(x[region].to_numpy()[use], design[use], y[use])}
        for label, use, design in (("PET device", slice(None), base),
                                   ("PET and MRI devices", slice(None), joint), ("GE 3T", is_ge, base))
        for region in (THALAMUS, STRIATUM)
    ]
    pd.DataFrame(rows).to_csv(output / "区域关联_设备敏感性.csv", index=False)
    crosstab = pd.crosstab([meta["scanner"], mri["mri_device"]], y)
    crosstab.to_csv(output / "设备与应答.csv")
    ids, predictor, outcome, settings, _, _ = dual.inputs()
    assert list(ids) == list(x.index)
    dual.OUT.mkdir(exist_ok=True)
    pd.DataFrame(dual.regional(predictor, outcome, settings)).to_csv(dual.OUT / "六区关联_双设备.csv", index=False)
    ge.prep_ge()


def fit_ablation(model):
    _, ids, x, y, settings, _, plans = dual.engine.verify_prepared(WORKDIR)
    dual.OUT = ABLATION
    dual.fit_model(model, ids, x, y, settings, validation.ablation_columns(settings)[model], plans)


def report():
    ge.report()
    ids, _, y, _, _, plans = dual.inputs()
    pd.DataFrame([dual.paired_summary(ids, y, plans)]).to_csv(dual.OUT / "57例_双设备_配对预测.csv", index=False)
    predictions = read_json(RESULT / "05_原四模型/02_汇总/predictions_PRIVATE.json")
    historical = read_json(OLD / "结果/05_原四模型/02_汇总/predictions_PRIVATE.json")
    assert predictions["participant_ids"] == historical["participant_ids"] == ids
    max_diff = float(np.max(np.abs(np.asarray(predictions["predictions"]["C"]) - np.asarray(historical["predictions"]["C"]))))
    assert max_diff <= 2e-12
    digest = dual.engine.plan_digest(plans)
    pred = {"CP": predictions["predictions"]["CP"]}
    for name in validation.ablation_columns():
        fit = read_json(ABLATION / name / "predictions_PRIVATE.json")
        assert fit["participant_ids"] == ids and fit["split_digest"] == digest
        pred[name] = fit["predictions"]
    measures = validation.evaluate_ablations({
        "status": "PASS", "participant_ids": ids, "predictions": pred,
        "model_split_digests": dict.fromkeys(pred, digest),
    }, y)
    for model in measures["models"].values():
        del model["mean_predictions"]
    dual.engine.write(ABLATION / "消融汇总.json", measures, boundary=ABLATION)
    dual.engine.write(RESULT / "预测核对.json", {
        "clinical_oof_max_abs_change": max_diff, "outer_and_joint_inner_split_digest": digest,
        "cases": len(ids), "responders": int(y.sum()),
    }, boundary=RESULT)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("prepare", "dual", "ge", "ablation", "report"))
    parser.add_argument("model", nargs="?")
    args = parser.parse_args()
    with threadpool_limits(limits=1):
        if args.stage == "prepare":
            prepare()
        elif args.stage == "dual":
            ids, x, y, settings, columns, plans = dual.inputs()
            dual.fit_model(args.model, ids, x, y, settings, columns[args.model], plans)
        elif args.stage == "ge":
            ge.engine.fit_one(ge.GE_WORK, args.model, execute=True)
        elif args.stage == "ablation":
            fit_ablation(args.model)
        else:
            report()
