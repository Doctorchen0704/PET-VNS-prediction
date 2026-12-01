"""Verify posterior-weighted thalamic measurements, lock NMF, then test response."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import false_discovery_control
from threadpoolctl import threadpool_limits

import 全脑NMF as nmf_run
from 同区及设备 import design_matrices, matched, THALAMUS
from 提取丘脑核团 import LABELS, volume_table
from 验收回传 import RUN, RETURN, FEATURES, read_json, read_table


OUT = RUN / "结果/18_0.5mm丘脑核团"
DATA = RUN / "回传数据_核团05mm"
LONG = DATA / "nuclei_05mm_long.csv"
REFERENCE = DATA / "native_reference.csv"
ETIV = RETURN / "几何/etiv_new.json"
PREVIOUS_T1 = RUN / "结果/11_丘脑核团/T1_nuclei_PRIVATE.csv"
LOCK = OUT / "选秩锁定.json"
SCORES = OUT / "成分得分_PRIVATE.csv"
SHIFTS = tuple(f"suvr_{axis}{displacement}" for axis in "RAS" for displacement in ("+1", "-1"))


def write_json(path, content):
    path.write_text(json.dumps(content, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def frozen_files():
    files = [LONG, REFERENCE, ETIV, PREVIOUS_T1, nmf_run.PET_DEVICES, nmf_run.MRI_DEVICES,
             OUT / "分析方案.md", Path(__file__), Path(nmf_run.__file__), Path(nmf_run.nmf.__file__)]
    return {str(path.relative_to(RUN.parent)): nmf_run.digest(path) for path in files}


def paired_wide(long, field, ids):
    wide = long.pivot(index="study_id", columns=["side", "nucleus"], values=field)
    return tuple(wide[side].loc[ids, list(LABELS)] for side in ("L", "R"))


def bilateral_mean(values, weights):
    left, right = values
    lw, rw = weights
    total = lw + rw
    return (left * lw + right * rw) / total.where(total > 0)


def inputs():
    raw = pd.read_csv(LONG)
    reference = read_table(REFERENCE, index="subject")
    meta = read_table(nmf_run.PET_DEVICES)
    ids = meta.index
    subjects = "sub-" + ids
    keys = pd.MultiIndex.from_product((subjects, ("L", "R"), tuple(LABELS)))
    observed = pd.MultiIndex.from_frame(raw[["subject", "side", "nucleus"]])
    assert len(ids) == 57 and observed.is_unique and set(observed) == set(keys)
    assert set(reference.index) == set(subjects) and reference["supraGM_native"].gt(0).all()
    assert reference["n_voxels"].gt(0).all()
    np.testing.assert_array_equal(raw["label"], raw["nucleus"].map(LABELS) + 100 * raw["side"].eq("R"))
    den = reference.loc[raw["subject"], "supraGM_native"].to_numpy()
    np.testing.assert_allclose(raw["pet_post_mean"] / den, raw["suvr_post"], rtol=1e-8, atol=0)
    np.testing.assert_allclose(raw["vol_soft_mm3"] / 1000, raw["vol_soft_mL"], rtol=1e-8, atol=0)
    probability_volume = raw["p_sum"] * 0.125
    ratio = probability_volume / raw["vol_soft_mm3"]
    np.testing.assert_allclose(ratio, 1, rtol=0.01, atol=0)
    np.testing.assert_allclose(probability_volume, raw["vol_soft_mm3"], rtol=0, atol=0.25)
    assert raw[["p_sum", "vol_soft_mm3", "suvr_post"]].gt(0).all().all()
    assert np.isfinite(raw[["p_sum", "vol_soft_mm3", "suvr_post"]]).all().all()
    present = raw["status"].eq("ok")
    assert raw["status"].isin(("ok", "empty_hard_label")).all()
    assert present.equals(raw["n_vox_05"].gt(0)) and raw["suvr_hard"].notna().equals(present)
    assert raw.loc[present, "valid_frac"].eq(1).all()
    # The return table rounds hard-label millilitres to four decimals.
    np.testing.assert_allclose(raw["n_vox_05"] * 0.000125, raw["vol_label_mL"], rtol=0, atol=5.00001e-5)
    np.testing.assert_allclose(raw.loc[present, "pet_mean_raw"] / den[present], raw.loc[present, "suvr_hard"], rtol=1e-8, atol=0)

    volume = {subject: volume_table(RETURN / "核团" / subject) for subject in subjects}
    expected = [volume[subject][{"L": "Left", "R": "Right"}[side]][nucleus]
                for subject, side, nucleus in raw[["subject", "side", "nucleus"]].itertuples(index=False, name=None)]
    np.testing.assert_allclose(raw["vol_soft_mm3"], expected, rtol=0, atol=1e-8)
    long = raw.assign(study_id=raw["subject"].str.removeprefix("sub-"))
    etiv = pd.Series(read_json(ETIV)).reindex(subjects).set_axis(ids)
    assert etiv.gt(0).all() and np.isfinite(etiv).all()
    t1 = sum(paired_wide(long, "vol_soft_mm3", ids)).div(etiv, axis=0)
    original_t1 = read_table(PREVIOUS_T1).loc[ids, list(LABELS)]
    np.testing.assert_allclose(t1, original_t1, rtol=1e-9, atol=0)
    posterior = paired_wide(long, "p_sum", ids)
    pet = bilateral_mean(paired_wide(long, "suvr_post", ids), posterior)
    hard_weights = paired_wide(long, "n_vox_05", ids)
    hard = bilateral_mean(paired_wide(long, "suvr_hard", ids), hard_weights)
    shifts = {name: bilateral_mean(paired_wide(long, name, ids), hard_weights) for name in SHIFTS}
    masses = sum(posterior)
    summed_mass, summed_signal = masses.sum(axis=1), (pet * masses).sum(axis=1)
    pooled = summed_signal / summed_mass
    rest = ((pet * masses).rsub(summed_signal, axis=0) / masses.rsub(summed_mass, axis=0))
    localization = np.log(pet / rest)
    nmf_run.core.positive_matrices((pet, t1))
    assert np.isfinite(localization).all().all()

    original = read_table(FEATURES / "pet_features.csv").loc[ids, THALAMUS]
    ref_2mm = pd.Series({sid: read_json(FEATURES / f"sub-{sid}/PET/pet_features.json")["qc"]
                       ["normalization"]["reference_means"]["supraGM"] for sid in ids})
    ratio_ref = reference.loc[subjects, "supraGM_native"].set_axis(ids) / ref_2mm
    mri = nmf_run.nmf.aligned(read_table(nmf_run.MRI_DEVICES), ids)
    devices = meta["scanner_indicator"].astype(str) + "/" + mri["mri_device"]
    qc_by_nucleus = pd.DataFrame({
        "nucleus": list(LABELS), "n_posterior_bilateral": pet.count().to_numpy(),
        "n_hard_bilateral": hard.count().to_numpy(),
        "soft_mm3_median_per_side": raw.groupby("nucleus")["vol_soft_mm3"].median().loc[list(LABELS)].to_numpy(),
        "median_abs_hard_vs_post_pct_bilateral": (100 * (hard / pet - 1).abs()).median().to_numpy(),
        "median_abs_1mm_shift_pct_bilateral_hard": pd.concat([100 * (v / hard - 1).abs() for v in shifts.values()]).median().to_numpy(),
    })
    qc = {"n": len(ids), "rows": len(raw), "unique_nuclei_per_side": len(LABELS),
          "posterior_entries": int(raw["suvr_post"].count()), "hard_empty": int((~present).sum()),
          "hard_empty_per_nucleus": {k: int(v) for k, v in raw.loc[~present, "nucleus"].value_counts().items()},
          "posterior_volume_relative_error_max": float(np.abs(ratio - 1).max()),
          "posterior_volume_abs_error_max_mm3": float((probability_volume - raw["vol_soft_mm3"]).abs().max()),
          "soft_volume_matches_local_fs": True, "t1_ratio_max_abs_diff": float((original_t1 - t1).abs().max().max()),
          "pooled_05_correlation_with_aseg_2mm": float(pooled.corr(original)),
          "reference_native_vs_2mm_ratio_quantiles": ratio_ref.quantile([0, .05, .5, .95, 1]).to_list(),
          "device_stratum_counts": {k: int(v) for k, v in devices.value_counts().items()}}
    return {"PET": pet, "T1": t1}, localization, pooled, hard, shifts, qc_by_nucleus, qc, meta, mri, devices


def accept():
    data = inputs()
    data[5].to_csv(OUT / "核团覆盖与位移.csv", index=False)
    write_json(OUT / "验收.json", data[6])
    print(json.dumps(data[6], ensure_ascii=False), flush=True)
    return data


def imaging(workers):
    if LOCK.exists():
        if read_json(LOCK)["inputs_sha256"] != frozen_files():
            raise ValueError("Locked NMF input or script changed")
        return
    hashes = frozen_files()
    frames, *_, devices = accept()
    splits = nmf_run.make_splits(np.array(list(LABELS)), devices)
    records = []
    with ProcessPoolExecutor(max_workers=workers) as pool:
        tasks = [(mode, rank, pool.submit(nmf_run.split_diagnostics, mode, rank,
                                         tuple(frames[m].to_numpy() for m in names), splits))
                 for mode, names in nmf_run.MODES.items() for rank in nmf_run.RANKS]
        for mode, rank, task in tasks:
            records.extend(task.result())
            print(f"{mode} rank {rank}: {len(splits)} split pairs complete", flush=True)
    diag = pd.DataFrame(records)
    assert len(diag) == len(nmf_run.MODES) * len(nmf_run.RANKS) * len(splits)
    assert np.isfinite(diag.select_dtypes("number")).all().all()
    summary, ranks = nmf_run.select_ranks(diag)
    diag.to_csv(OUT / "分半与留出重构逐次.csv", index=False)
    summary.to_csv(OUT / "选秩诊断.csv")
    nmf_run.OUT = OUT
    nmf_run.lock_scores(frames, ranks)
    assert hashes == frozen_files()
    write_json(LOCK, {"outcome_used": False, "selected_ranks": ranks, "n_splits": len(splits),
                      "ranks_tested": nmf_run.RANKS, "inputs_sha256": hashes,
                      "score_sha256": nmf_run.digest(SCORES),
                      "loadings_sha256": nmf_run.digest(OUT / "成分载荷.csv")})
    print(summary.round(4).to_string(), flush=True)
    print(f"Ranks locked before loading outcomes: {ranks}", flush=True)


def family(frame, design, y, resample=False):
    rows = pd.DataFrame([{"feature": key, **matched.effect(frame[key], design, y)} for key in frame])
    rows["q_bh"] = false_discovery_control(rows["p"].to_numpy())
    rows["p_holm"] = nmf_run.nmf.holm(rows["p"].to_numpy())
    if resample:
        from NMF方法复核 import wild_test

        boot = wild_test(frame.to_numpy(), design, list(frame)).rename(columns={"score": "feature"})
        np.testing.assert_allclose(rows["p"], boot["raw_HC3_t_p"], rtol=1e-9, atol=1e-13)
        rows = rows.merge(boot.drop(columns="raw_HC3_t_p"), on="feature", validate="one_to_one")
    return rows


def hard_sensitivity(posterior, hard, shifts, design, y):
    records = []
    for key in posterior:
        use = hard[key].notna().to_numpy()
        d, response = design[use], y[use]
        row = {"nucleus": key, "n": int(use.sum()), "n_responders": int(response.sum())}
        if min(len(response) - int(response.sum()), int(response.sum())) >= 2 and len(d) > d.shape[1]:
            if np.linalg.matrix_rank(d) == d.shape[1] and np.max(np.diag(d @ np.linalg.pinv(d))) < 1 - 1e-8:
                for name, frame in {"posterior_matched": posterior, "hard": hard, **shifts}.items():
                    values = frame[key].to_numpy()[use]
                    if np.isfinite(values).all():
                        row.update({f"{name}_{k}": v for k, v in matched.effect(values, d, response).items()})
        records.append(row)
    return pd.DataFrame(records)


def outcomes():
    lock = read_json(LOCK)
    assert lock["outcome_used"] is False and lock["inputs_sha256"] == frozen_files()
    assert lock["score_sha256"] == nmf_run.digest(SCORES)
    assert lock["loadings_sha256"] == nmf_run.digest(OUT / "成分载荷.csv")
    frames, localization, pooled, hard, shifts, _, _, meta, mri, _ = inputs()
    ids = frames["PET"].index
    x = nmf_run.nmf.aligned(read_table(nmf_run.INPUT / "predictors.csv"), ids)
    y = nmf_run.nmf.aligned(read_table(nmf_run.INPUT / "outcomes.csv"), ids)["responder_12m"].to_numpy(int)
    assert len(y) == 57 and set(y) == {0, 1} and int(y.sum()) == 32
    _, design = design_matrices(x, meta, mri, y)
    assert np.linalg.matrix_rank(design) == design.shape[1]
    scores = nmf_run.nmf.aligned(read_table(SCORES), ids)
    expected = [f"{mode}_F{i+1}" for mode, k in lock["selected_ranks"].items() for i in range(k)]
    assert list(scores) == expected

    tests = {"PET核团": (frames["PET"], True), "T1核团": (frames["T1"], True),
             "PET核团相对定位": (localization, True), "NMF成分": (scores, True),
             "丘脑整体参照": (pd.DataFrame({"posterior_05mm": pooled,
                                               "aseg_2mm": x[THALAMUS],
                                               "T1_sum_nuclei": frames["T1"].sum(axis=1),
                                               "T1_aseg": x["t1__t1_thalamus_volume"]}), False)}
    for name, (frame, bootstrap) in tests.items():
        table = family(frame, design, y, bootstrap)
        if name == "NMF成分":
            table["r_with_pooled_posterior_SUVR"] = table["feature"].map(scores.corrwith(pooled))
            table["r_with_summed_nuclear_volume_eTIV"] = table["feature"].map(scores.corrwith(frames["T1"].sum(axis=1)))
        table.to_csv(OUT / f"{name}与应答.csv", index=False)
        print(f"{name}: {len(table)} tests, min BH {table['q_bh'].min():.6g}, "
              f"min Holm {table['p_holm'].min():.6g}, positives at .05 Holm {(table['p_holm'] < .05).sum()}", flush=True)
        if name in ("NMF成分", "PET核团相对定位"):
            print(table.sort_values("p").head(5).round(5).to_string(index=False), flush=True)
    hard_sensitivity(frames["PET"], hard, shifts, design, y).to_csv(OUT / "硬标签与位移敏感性.csv", index=False)
    write_json(OUT / "结局核对.json", {"n": len(y), "responders": int(y.sum()), "design_columns": design.shape[1],
                                       "outcomes_sha256": nmf_run.digest(nmf_run.INPUT / "outcomes.csv"),
                                       "nmf_lock_sha256": nmf_run.digest(LOCK), "ranks": lock["selected_ranks"]})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("accept", "imaging", "outcomes", "all"))
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()
    os.umask(0o077)
    with threadpool_limits(limits=1):
        if args.stage == "accept":
            accept()
        if args.stage in ("imaging", "all"):
            imaging(args.workers)
        if args.stage in ("outcomes", "all"):
            outcomes()
