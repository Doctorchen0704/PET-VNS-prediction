"""Check the returned features against the frozen cohort, sidecars and old measurements."""

import json
from pathlib import Path

import numpy as np
import pandas as pd


RUN = Path(__file__).resolve().parent
RETURN = RUN / "回传数据"
OLD = RUN.parent / "复现与补充分析_20261117"
CODE = RUN.parent.parent / "代码"
FEATURES = RETURN / "04_特征"


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def read_table(path, index="study_id", **kwargs):
    result = pd.read_csv(path, **kwargs).set_index(index)
    if not result.index.is_unique:
        raise ValueError(f"Duplicate identifiers in {path.name}")
    return result


def distribution(values):
    values = np.asarray(values, float)
    return {
        "min": float(values.min()), "median": float(np.median(values)),
        "mean": float(values.mean()), "p95": float(np.quantile(values, 0.95)),
        "max": float(values.max()),
    }


def ensure_keys(data, expected, name):
    if set(data) != set(expected):
        raise ValueError(f"Cohort mismatch in {name}")


def verify_features(ids, tables):
    keys = list(tables["roi82"].columns)
    references = []
    for sid in ids:
        subject = f"sub-{sid}"
        pet = read_json(FEATURES / subject / "PET/pet_features.json")
        t1 = read_json(FEATURES / subject / "T1/t1_features.json")
        for record, table in ((pet, "pet_features"), (t1, "t1_features")):
            assert (record["subject"], record["study_id"]) == (subject, sid)
            expected = tables[table].loc[sid]
            np.testing.assert_allclose(
                [record["canonical_features"][name] for name in expected.index],
                expected, atol=0, rtol=6e-12,
            )
        assert pet["reference"] == "supraGM" and pet["roi82_features"] == keys
        np.testing.assert_allclose(pet["roi82_values"], tables["roi82"].loc[sid], atol=0, rtol=6e-12)
        details = pet["roi82_details"]
        for table, field in (("roi82_label_voxels", "label_voxels"), ("roi82_valid_voxels", "valid_pet_voxels")):
            np.testing.assert_array_equal([details[key][field] for key in keys], tables[table].loc[sid])
        normalization = pet["qc"]["normalization"]
        assert normalization["reference_intensity_gate_pass"] and pet["qc"]["roi82_missing_values"] == 0
        references.append(normalization["reference_means"]["supraGM"])
    counts = tables["roi82_valid_voxels"] / tables["roi82_label_voxels"]
    assert counts.le(1).all().all() and counts.ge(0.95).all().all()
    reference = pd.Series(references, index=ids, name="supraGM")
    assert np.isfinite(reference).all() and reference.gt(0).all()
    return reference, float(counts.min().min())


def compare_features(tables, reference):
    result = {}
    for key in ("pet_features", "t1_features", "roi82"):
        new = tables[key]
        old = read_table(OLD / f"结果/01_影像特征/{key}.csv").loc[new.index, new.columns]
        returned = read_table(RETURN / f"对照表/cmp_{'feat82' if key == 'roi82' else 'pet6' if key == 'pet_features' else 't1_6'}_old_vs_new.csv")
        delta = 100 * (new / old - 1)
        # The server comparator uses the original delivered arrays. The local
        # re-extraction is an additional, independent historical reference.
        np.testing.assert_allclose(delta, returned.loc[new.index, new.columns], rtol=0, atol=2e-5)
        result[key] = {
            "pairs": int(delta.size), "absolute_percent": distribution(np.abs(delta)),
            "signed_percent_by_region": {col: distribution(delta[col]) for col in delta} if key != "roi82" else {},
            "n_abs_percent_gt_2": int((np.abs(delta) > 2).to_numpy().sum()),
            "n_abs_percent_gt_5": int((np.abs(delta) > 5).to_numpy().sum()),
            "n_abs_percent_gt_10": int((np.abs(delta) > 10).to_numpy().sum()),
        }
    old_ref = read_table(
        CODE / "步骤01_04/依据/reference_means_original.tsv", "subject", sep="\t",
    )["supraGM"]
    previous = old_ref.rename(index=lambda name: name.removeprefix("sub-")).loc[reference.index]
    result["supraGM_reference"] = distribution(100 * (reference / previous - 1))
    return result


def verify_geometry(subjects):
    stats = {}
    for name in ("lta_shift_thalamus", "grid_check", "old_vs_new_seg", "mask_audit_57", "mask_stats_57"):
        table = pd.DataFrame(read_json(RETURN / f"几何/{name}.json")).set_index("subject")
        ensure_keys(table.index, subjects, name)
        assert table.index.is_unique
        if name == "grid_check":
            assert set(table["status"]) == {"ok"} and table[["same_shape", "same_affine"]].all().all()
            assert table["pet_zero_frac_in_brain"].max() < 0.001
        stats[name] = {
            col: distribution(table[col])
            for col in table.select_dtypes(include="number")
        }
    geometry = read_json(RETURN / "几何/geometry_new57.json")
    ensure_keys(geometry, subjects, "native FreeSurfer geometry record")
    for records in geometry.values():
        ref = records["T1.mgz"]
        for name in ("T1.mgz", "brainmask.mgz", "aparc+aseg.mgz"):
            image = records[name]
            assert image["shape"] == [256, 256, 256] and image["zooms"] == [1, 1, 1]
            np.testing.assert_allclose(image["affine"], ref["affine"], rtol=0, atol=1e-3)
    etiv = pd.Series(read_json(RETURN / "几何/etiv_new.json"), dtype=float)
    ensure_keys(etiv.index, subjects, "new eTIV records")
    previous = read_table(RETURN / "对照表/old_etiv.csv", "subject")["etiv"].loc[etiv.index]
    stats["eTIV_change_absolute_percent"] = distribution(np.abs(100 * (etiv / previous - 1)))
    return stats


def main():
    frozen = read_table(CODE / "步骤05_分析数据/固定设置/cohort.csv")
    ids = frozen.index
    subjects = {f"sub-{sid}" for sid in ids}
    assert len(ids) == 57
    for directory in ("04_特征", "核团"):
        ensure_keys([p.name for p in (RETURN / directory).glob("sub-*") if p.is_dir()], subjects, directory)
    qc = read_table(RETURN / "质控/qc_newrun.tsv", "subject", sep="\t")
    visual = read_table(RETURN / "质控/qc_visual_review_57.tsv", "subject", sep="\t")
    ensure_keys(qc.index, subjects, "current QC")
    ensure_keys(visual.index, subjects, "visual QC")
    ensure_keys([p.name.removesuffix("_recon.png") for p in (RETURN / "质控/recon_all_montages").glob("*.png")], subjects, "QC montages")
    assert qc["segmentation_review"].equals(visual["verdict"].loc[qc.index])
    assert set(qc["segmentation_review"]) <= {"PASS", "PASS_WITH_ATTENTION"}
    assert qc[["source_review", "registration_review", "coverage_review"]].eq("PASS").all().all()

    sizes = {"pet_features": 6, "t1_features": 6, "roi82": 82, "roi82_label_voxels": 82, "roi82_valid_voxels": 82}
    tables = {}
    for name, columns in sizes.items():
        table = read_table(FEATURES / f"{name}.csv")
        ensure_keys(table.index, ids, name)
        assert table.shape == (57, columns) and np.isfinite(table).all().all() and table.gt(0).all().all()
        tables[name] = table.loc[ids]
    reference, minimum_coverage = verify_features(ids, tables)
    audit = {
        "subjects": len(ids),
        "source_segmentation_registration_coverage_flags": {
            col: {key: int(count) for key, count in qc[col].value_counts().items()}
            for col in qc if col.endswith("_review")
        },
        "feature_shapes": {name: list(table.shape) for name, table in tables.items()},
        "minimum_regional_pet_coverage": minimum_coverage,
        "new_old_feature_changes": compare_features(tables, reference),
        "server_geometry_qc_summaries": verify_geometry(subjects),
        "raw_images_and_full_recon_logs_in_archive": False,
    }
    (RUN / "回传验收.json").write_text(json.dumps(audit, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
    print(f"Verified {len(ids)} cases, all five feature tables against their sidecars and previous data.")


if __name__ == "__main__":
    main()
