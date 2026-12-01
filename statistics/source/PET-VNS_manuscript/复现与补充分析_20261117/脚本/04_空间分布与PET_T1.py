"""Estimate outcome-related effects from the re-extracted, anatomically matched data."""

import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from scipy.stats import false_discovery_control


WORK = Path(__file__).resolve().parents[1]
LIB = WORK / "输入/交接代码/程序库"
RESULT = WORK / "结果"
sys.path[:0] = [str(LIB), str(LIB / "src")]
from pet_vns_prediction.associations import hc3_fit
from pet_vns_prediction.features import parse_aparc, parse_aseg
from STEP05_clinical_data_assembly.table_io import clinical_design, keyed_csv


MRI_LABELS = {
    "DISCOVERY MR750w": "GE 3T",
    "Achieva": "Philips 3T",
    "uMR Jupiter": "UIH 5T",
}
THALAMUS = "thalamus"
STRIATO = ("caudate", "putamen", "pallidum", "accumbens")
OTHER_DEEP = ("hippocampus", "amygdala")


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def t1_and_acquisition(ids, pairs):
    rows, metadata = [], []
    for sid in ids:
        subject = f"sub-{sid}"
        stats = LIB.parent / "步骤01_04/结果/02_分区" / subject / "stats"
        etiv, _ = parse_aseg(stats / "aseg.stats")
        volumes = {}
        for line in (stats / "aseg.stats").read_text(encoding="utf-8").splitlines():
            parts = line.split()
            if len(parts) >= 5 and parts[0].isdigit():
                volumes[int(parts[1])] = float(parts[3]) / etiv
        hemispheres = {
            "L": parse_aparc(stats / "lh.aparc.stats"),
            "R": parse_aparc(stats / "rh.aparc.stats"),
        }
        row = {"study_id": sid}
        for pair in sorted(pairs):
            for side, token in (("L", "left"), ("R", "right")):
                label = int(pairs[pair][token])
                row[f"{side}_{pair}"] = (
                    hemispheres[side][pair]["thickness_mm"] if label >= 1000 else volumes[label]
                )
        rows.append(row)
        files = list((WORK / "输入/BIDS" / subject / "anat").glob("*_T1w.json"))
        if len(files) != 1:
            raise ValueError("Expected one reviewed T1w sidecar for each study")
        acquisition = read_json(files[0])
        platform = " ".join(acquisition["ManufacturersModelName"].split())
        metadata.append({
            "study_id": sid,
            "mri_device": MRI_LABELS[platform],
            "field_strength_t": acquisition["MagneticFieldStrength"],
            "sequence": acquisition.get("SequenceName") or acquisition.get("ScanningSequence"),
            "repetition_time_s": acquisition.get("RepetitionTime"),
            "echo_time_s": acquisition.get("EchoTime"),
            "inversion_time_s": acquisition.get("InversionTime"),
            "flip_angle_deg": acquisition.get("FlipAngle"),
            "slice_thickness_mm": acquisition.get("SliceThickness"),
        })
    return pd.DataFrame(rows).set_index("study_id"), pd.DataFrame(metadata).set_index("study_id")


def pooled_sd(values, y):
    responders = values[y == 1]
    nonresponders = values[y == 0]
    return np.sqrt(
        ((len(responders) - 1) * responders.var(axis=0, ddof=1)
         + (len(nonresponders) - 1) * nonresponders.var(axis=0, ddof=1)) / (len(y) - 2)
    )


def effect(values, design, y):
    values = np.asarray(values, dtype=float)
    fit = hc3_fit(design, values)
    sd = float(pooled_sd(values, y))
    out = {
        "n": len(y),
        "difference": float(fit["beta"][1]),
        "ci95_low": float(fit["lo"][1]),
        "ci95_high": float(fit["hi"][1]),
        "standardized_difference": float(fit["beta"][1] / sd),
        "standardized_ci95_low": float(fit["lo"][1] / sd),
        "standardized_ci95_high": float(fit["hi"][1] / sd),
        "p": float(fit["p"][1]),
    }
    return out


def bilateral(pet, counts, name):
    columns = [f"L_{name}", f"R_{name}"]
    values = pet[columns].to_numpy()
    weights = counts[columns].to_numpy()
    return (values * weights).sum(axis=1) / weights.sum(axis=1)


def geom(values):
    return np.exp(np.log(np.column_stack(values)).mean(axis=1))


def paired_modality_intervals(values, design, y, groups):
    rng = np.random.default_rng(20261117)
    levels = [np.flatnonzero(groups == label) for label in sorted(set(groups))]
    sampled = []
    for _ in range(2000):
        indices = np.concatenate([rng.choice(group, size=len(group), replace=True) for group in levels])
        x = design[indices]
        z = values[indices]
        if np.linalg.matrix_rank(x) < x.shape[1]:
            continue
        coefficient = np.linalg.lstsq(x, z, rcond=None)[0][1]
        scale = pooled_sd(z, y[indices])
        if np.any(scale <= 0):
            continue
        standardized = coefficient / scale
        sampled.append(standardized[:2] - standardized[2:])
    if not sampled:
        raise ValueError("The matched scanner-and-response bootstrap was not estimable")
    intervals = np.quantile(sampled, [0.025, 0.975], axis=0).T
    return intervals, len(sampled)


def main():
    step02 = RESULT / "02_分析输入"
    step01 = RESULT / "01_影像特征"
    pet = keyed_csv(step01 / "roi82.csv")
    counts = keyed_csv(step01 / "roi82_valid_voxels.csv").loc[pet.index]
    x = keyed_csv(step02 / "predictors.csv").loc[pet.index]
    meta = keyed_csv(step02 / "metadata.csv").loc[pet.index]
    y = keyed_csv(step02 / "outcomes.csv").loc[pet.index, "responder_12m"].to_numpy(int)
    pairs = read_json(LIB / "configs/roi82.json")["bilateral_pairs"]
    t1, mri = t1_and_acquisition(pet.index, pairs)
    if not t1.columns.equals(pet.columns) or not (pet.gt(0).all().all() and t1.gt(0).all().all()):
        raise ValueError("The matched 82 regional measurements must be available and positive in both modalities")
    clinical = clinical_design(x)
    base = np.c_[np.ones(len(y)), y, clinical, meta["scanner_indicator"].to_numpy(int)]
    joint = np.c_[base, mri["mri_device"].eq("Philips 3T"), mri["mri_device"].eq("UIH 5T")]

    cortex = [name for name in sorted(pairs) if int(pairs[name]["left"]) >= 1000]
    estimates = []
    for column in pet:
        anatomy = column[2:]
        compartment = (
            "Cortex" if anatomy in cortex else
            "Thalamus" if anatomy == THALAMUS else
            "Striatopallidal" if anatomy in STRIATO else
            "Other subcortical"
        )
        estimates.append({
            "region": column,
            "compartment": compartment,
            **{f"pet_{k}": v for k, v in effect(pet[column], base, y).items()},
            **{f"pet_matched_{k}": v for k, v in effect(pet[column], joint, y).items()},
            **{f"t1_matched_{k}": v for k, v in effect(t1[column], joint, y).items()},
        })
    regional = pd.DataFrame(estimates)

    anchor_pet = [
        x["pet_supraGM__vns_thalamus"].to_numpy(),
        x["pet_supraGM__vns_striatopallidal"].to_numpy(),
    ]
    names = ["Thalamus", "Striatopallidal"]
    other = geom([bilateral(pet, counts, name) for name in OTHER_DEEP])
    whole_cortex = geom([bilateral(pet, counts, name) for name in cortex])
    compartments = pd.DataFrame([
        {"region": name, **effect(value, base, y)}
        for name, value in zip(names + ["Other subcortical", "Cortex"], anchor_pet + [other, whole_cortex], strict=True)
    ])
    contrasts = pd.DataFrame([
        {"anchor": name, "reference": "Hippocampus and amygdala", **effect(np.log(value / other), base, y)}
        for name, value in zip(names, anchor_pet, strict=True)
    ])
    contrasts["q_bh_two_contrasts"] = false_discovery_control(contrasts["p"].to_numpy(), method="bh")
    contrast_cortex = pd.DataFrame([
        {"anchor": name, "reference": "Cortex", **effect(np.log(value / whole_cortex), base, y)}
        for name, value in zip(names, anchor_pet, strict=True)
    ])

    anchor_t1 = [
        t1[["L_thalamus", "R_thalamus"]].sum(axis=1).to_numpy(),
        t1[[f"{side}_{r}" for r in STRIATO for side in ("L", "R")]].sum(axis=1).to_numpy(),
    ]
    groups = np.array([
        f"{p}/{m}/{z}" for p, m, z in zip(meta["scanner"], mri["mri_device"], y, strict=True)
    ])
    intervals, draws = paired_modality_intervals(np.column_stack(anchor_pet + anchor_t1), joint, y, groups)
    matched = []
    for i, name in enumerate(names):
        metabolism = effect(anchor_pet[i], joint, y)
        morphology = effect(anchor_t1[i], joint, y)
        matched.append({
            "region": name,
            **{f"pet_{k}": v for k, v in metabolism.items()},
            **{f"t1_{k}": v for k, v in morphology.items()},
            "pet_minus_t1_standardized_difference":
                metabolism["standardized_difference"] - morphology["standardized_difference"],
            "paired_ci95_low": intervals[i, 0],
            "paired_ci95_high": intervals[i, 1],
            "valid_bootstrap_draws": draws,
        })

    ge = mri["mri_device"].eq("GE 3T").to_numpy()
    device = pd.DataFrame([
        {"cohort": cohort, "region": name, **effect(value[subset], design[subset], y[subset])}
        for cohort, subset, design in (("Original", np.ones(len(y), bool), base),
                                       ("PET and MRI devices", np.ones(len(y), bool), joint),
                                       ("GE 3T", ge, base))
        for name, value in zip(names, anchor_pet, strict=True)
    ])
    out = RESULT / "04_空间与形态"
    out.mkdir(exist_ok=False)
    t1.to_csv(out / "t1_82_private.csv")
    mri.to_csv(out / "mri_acquisition_private.csv")
    regional.to_csv(out / "82区_PET与T1效应.csv", index=False)
    compartments.to_csv(out / "四组解剖分布.csv", index=False)
    contrasts.to_csv(out / "区域对比.csv", index=False)
    contrast_cortex.to_csv(out / "与皮层对比_描述性.csv", index=False)
    pd.DataFrame(matched).to_csv(out / "核心两区_同区PET_T1.csv", index=False)
    device.to_csv(out / "区域关联_设备敏感性.csv", index=False)
    print(f"{len(y)} patients, {len(regional)} matched regions, {draws}/2000 modality bootstrap draws")


if __name__ == "__main__":
    main()
