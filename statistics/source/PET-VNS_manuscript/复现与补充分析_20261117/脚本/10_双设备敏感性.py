"""Compare models on the original folds with both equipment terms in both arms."""

import argparse
from dataclasses import replace
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits


WORK = Path(__file__).resolve().parents[1]
RESULT = WORK / "结果"
LIB = WORK / "输入/交接代码/步骤07_预测与作图/数值内核"
KERNEL = LIB / "STEP07_prediction_models/scanner_adjusted_four_models"
ASSEMBLY = WORK / "输入/交接代码/程序库"
sys.path[:0] = [str(KERNEL), str(LIB / "src"), str(ASSEMBLY)]
import run_four_models as engine
from pet_vns_prediction import associations, core
from STEP05_clinical_data_assembly.table_io import clinical_design


OUT = RESULT / "10_双设备敏感性"
MRI_FIELDS = {"mri_philips": "Philips 3T", "mri_uih": "UIH 5T"}
MODELS = ("CT", "CPT")


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def inputs():
    _, ids, x, y, settings, columns, plans = engine.verify_prepared(
        RESULT / "05_原四模型/01_准备及拟合"
    )
    mri = pd.read_csv(
        RESULT / "04_空间与形态/mri_acquisition_private.csv",
        dtype={"study_id": str},
    ).set_index("study_id")
    if not mri.index.is_unique or set(mri.index) != set(ids):
        raise ValueError("Equipment records must contain the same participants")
    if set(mri["mri_device"]) != {"GE 3T", *MRI_FIELDS.values()}:
        raise ValueError("Expected the original three MRI devices")
    for field, device in MRI_FIELDS.items():
        x[field] = np.where(mri.loc[ids, "mri_device"].eq(device), "yes", "no")
    settings = replace(
        settings,
        clinical=settings.clinical + tuple(MRI_FIELDS),
        categories={**settings.categories, **dict.fromkeys(MRI_FIELDS, ("no", "yes"))},
    )
    columns = {model: tuple(columns[model]) + tuple(MRI_FIELDS) for model in MODELS}
    for fields in columns.values():
        core.validate_inputs(x, y, settings, fields)
    return ids, x, y, settings, columns, plans


def regional(x, y, settings):
    device = np.c_[
        x[engine.SCANNER].eq(engine.LEVELS[1]).to_numpy(int),
        *(x[field].eq("yes").to_numpy(int) for field in MRI_FIELDS),
    ]
    design = np.c_[clinical_design(x), device]
    return associations.association_family(
        x[list(settings.pet)].to_numpy(float), y.to_numpy(int),
        {"clinical5_pet_and_mri_equipment": design},
        region_names=settings.pet, expected_tests=6,
    )


def fit_model(model, ids, x, y, settings, fields, plans):
    folder = OUT / model
    folder.mkdir(parents=True, exist_ok=False)
    matrices = np.full((settings.repeats, len(ids)), np.nan)
    seen = np.zeros(matrices.shape, int)
    audits = []
    for i, plan in enumerate(plans):
        fit = engine.fit_fold(model, x, y, fields, settings, plan, lambda: None)
        engine.write(folder / f"fold_{i:03d}_PRIVATE.json", fit, boundary=folder)
        matrices[plan["repeat"], plan["test"]] = fit["prediction"]
        seen[plan["repeat"], plan["test"]] += 1
        audits.extend(fit["audit"])
    if not np.all(seen == 1) or not np.isfinite(matrices).all():
        raise ValueError("Each participant must be scored once per held-out repetition")
    digest = engine.plan_digest(plans)
    core.assert_training_isolation({
        "plans": plans, "audit": audits, "participant_ids": ids,
        "model_split_digests": {model: digest},
    })
    engine.write(folder / "predictions_PRIVATE.json", {
        "participant_ids": ids, "model": model, "predictions": matrices,
        "split_digest": digest, "independent_fit_checks": len(plans),
    }, boundary=folder)


def paired_summary(ids, y, plans):
    import importlib
    metrics = importlib.import_module("06_设备敏感性")
    fits = [read(OUT / model / "predictions_PRIVATE.json") for model in MODELS]
    digest = engine.plan_digest(plans)
    if any(fit["participant_ids"] != ids or fit["split_digest"] != digest for fit in fits):
        raise ValueError("The two model arms must have matching prepared cohorts and folds")
    pred = {fit["model"]: np.asarray(fit["predictions"]) for fit in fits}
    return metrics.paired_row("57 patients, both equipment terms", y.to_numpy(int), pred, stratify_outcome=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("regions", "CT", "CPT", "report"))
    stage = parser.parse_args().stage
    ids, x, y, settings, columns, plans = inputs()
    if stage == "regions":
        OUT.mkdir(parents=True, exist_ok=True)
        rows = regional(x, y, settings)
        pd.DataFrame(rows).to_csv(OUT / "六区关联_双设备.csv", index=False)
    elif stage == "report":
        pd.DataFrame([paired_summary(ids, y, plans)]).to_csv(
            OUT / "57例_双设备_配对预测.csv", index=False
        )
    else:
        with threadpool_limits(limits=1):
            fit_model(stage, ids, x, y, settings, columns[stage], plans)


if __name__ == "__main__":
    main()
