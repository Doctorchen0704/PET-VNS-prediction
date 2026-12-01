"""Check the native nuclei estimates and map coarse atlas masks onto the returned PET grids."""

from itertools import product
import json

import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
import nibabel as nib
import numpy as np
import pandas as pd
from scipy.ndimage import affine_transform

from 验收回传 import RUN, RETURN, CODE, FEATURES, distribution, read_json, read_table


OUT = RUN / "结果/11_丘脑核团"
# FreeSurfer v7.4.1 FreeSurferColorLUT. The right hemisphere uses ID + 100.
LABELS = {
    "AV": 8103, "CeM": 8104, "CL": 8105, "CM": 8106, "LD": 8108,
    "LGN": 8109, "LP": 8110, "L-Sg": 8111, "MDl": 8112, "MDm": 8113,
    "MGN": 8115, "MV(Re)": 8116, "Pc": 8117, "Pf": 8118, "Pt": 8119,
    "PuA": 8120, "PuI": 8121, "PuL": 8122, "PuM": 8123, "VA": 8126,
    "VAmc": 8127, "VLa": 8128, "VLp": 8129, "VM": 8130, "VPL": 8133,
}
MRI_GROUPS = {
    "anterior": ("AV",),
    "lateral": ("LD", "LP", "L-Sg"),
    "medial_midline": ("MDl", "MDm", "MV(Re)", "Pt"),
    "intralaminar": ("CeM", "CL", "CM", "Pc", "Pf"),
    "ventral": ("VA", "VAmc", "VLa", "VLp", "VM", "VPL"),
    "pulvinar": ("PuA", "PuI", "PuL", "PuM"),
    "geniculate": ("LGN", "MGN"),
}
PET_GROUPS = {
    "ventral": MRI_GROUPS["ventral"],
    "mediodorsal": ("MDl", "MDm"),
    "pulvinar": MRI_GROUPS["pulvinar"],
}
SHIFTS = {"primary": np.zeros(3), **{
    f"{axis}{sign:+d}mm": np.eye(3)[index] * sign
    for index, axis in enumerate("RAS") for sign in (1, -1)
}}


def volume_table(folder):
    rows = [line.split() for line in (folder / "ThalamicNuclei.v13.T1.volumes.txt").read_text().splitlines() if line.strip()]
    values = {name: float(value) for name, value in rows}
    expected = set(LABELS) | {"Whole_thalamus"}
    assert len(rows) == len(values) == 2 * len(expected)
    by_side = {}
    for side, tag in (("Left", "lh"), ("Right", "rh")):
        side_values = {key: values[f"{side}-{key}"] for key in expected}
        stats = (folder / f"thalamic-nuclei.{tag}.v13.T1.stats").read_text().splitlines()
        from_stats = {name: float(value) for _, _, _, value, name in
                      (line.split() for line in stats if line.strip() and not line.startswith("#"))}
        assert side_values == from_stats and all(np.isfinite(v) and v > 0 for v in side_values.values())
        np.testing.assert_allclose(sum(side_values[key] for key in LABELS), side_values["Whole_thalamus"],
                                   rtol=0, atol=2e-5)
        by_side[side] = side_values
    return by_side


def corners(low, high):
    return np.asarray(list(product(*zip(low, high, strict=True))))


def grid_crop(labels, pet, native):
    image = np.asarray(labels.dataobj, dtype=np.int16)
    unknown = set(np.unique(image)) - {0, *LABELS.values(), *(v + 100 for v in LABELS.values())}
    if unknown:
        raise ValueError(f"Unexpected segmentation codes in {labels.get_filename()}: {sorted(unknown)}")
    assert image.max() > 0 and np.allclose(labels.header.get_zooms()[:3], 0.5, rtol=0, atol=1e-6)
    assert pet.shape == (128, 128, 128) and np.allclose(pet.affine[:3, :3], 2 * np.eye(3), rtol=0, atol=1e-5)
    points = np.argwhere(image > 0)
    world_corners = nib.affines.apply_affine(labels.affine, corners(points.min(axis=0), points.max(axis=0)))
    in_native = nib.affines.apply_affine(np.linalg.inv(native["affine"]), world_corners)
    assert np.min(in_native) > 1 and np.max(in_native) < 254
    pivot_world = nib.affines.apply_affine(labels.affine, points.mean(axis=0))
    # In scanner RAS the left side is lower X than the right. Compare actual labeled
    # centers, not the scanner origin, which may be off the anatomical midline.
    code_at = image[tuple(points.T)]
    left, right = [nib.affines.apply_affine(labels.affine, points[member].mean(axis=0)) for
                   member in (code_at < 8200, code_at >= 8200)]
    assert 10 < right[0] - left[0] < 40
    in_pet = nib.affines.apply_affine(np.linalg.inv(pet.affine), world_corners)
    low = np.floor(in_pet.min(axis=0)).astype(int) - 4
    high = np.ceil(in_pet.max(axis=0)).astype(int) + 5
    assert np.all(low >= 0) and np.all(high <= np.asarray(pet.shape))
    subset = tuple(slice(start, stop) for start, stop in zip(low, high, strict=True))
    # The unchanged PET sampling lattice is used for the primary and all shifted
    # label selections. The original raw-to-T1 resampling is already in this PET.
    intensities = np.asarray(pet.dataobj[subset], dtype=np.float64)
    assert np.isfinite(intensities).all() and np.min(intensities) >= 0
    pivot = nib.affines.apply_affine(np.linalg.inv(pet.affine), pivot_world) - low
    transform = np.linalg.solve(labels.affine, pet.affine)
    inverse_labels = np.linalg.inv(labels.affine)
    mapped = {
        name: affine_transform(
            image, transform[:3, :3],
            offset=transform[:3, 3] + transform[:3, :3] @ low - inverse_labels[:3, :3] @ shift,
            output_shape=intensities.shape, order=0, mode="constant", cval=0, prefilter=False,
        ) for name, shift in SHIFTS.items()
    }
    missing_hard_labels = 50 - (len(np.unique(image)) - 1)
    return intensities, mapped, np.rint(pivot).astype(int), missing_hard_labels


def mask_result(intensities, mapping, subject, shift):
    valid = intensities > 0
    union = mapping > 0
    rows, combined = [], np.where(union, 4, 0).astype(np.int8)
    for number, (group, names) in enumerate(PET_GROUPS.items(), start=1):
        codes = [LABELS[name] for name in names]
        left = np.isin(mapping, codes)
        right = np.isin(mapping, [code + 100 for code in codes])
        group_mask = left | right
        measured = group_mask & valid
        remainder = union & ~group_mask & valid
        n_total = int(group_mask.sum())
        n_valid = int(measured.sum())
        assert n_total > 0 and n_valid > 0 and remainder.any()
        combined[group_mask] = number
        rows.append({
            "study_id": subject, "shift": shift, "region": group,
            "left_voxels": int(left.sum()), "right_voxels": int(right.sum()),
            "voxels": n_total, "valid_voxels": n_valid, "coverage": n_valid / n_total,
            "suvr": float(intensities[measured].mean()), "remainder_suvr": float(intensities[remainder].mean()),
            "union_valid_voxels": int((union & valid).sum()),
            "union_suvr": float(intensities[union & valid].mean()),
        })
    return rows, combined


def save_contacts(cases, directories):
    palette = ListedColormap(["#d55e00", "#009e73", "#56b4e9", "#cc79a7"])
    for ix in range(0, len(cases), 19):
        batch = cases[ix:ix + 19]
        figure, axes = plt.subplots(len(batch), 3, figsize=(8.4, 0.9 * len(batch)), layout="tight")
        for r, ((subject, values, masks, pivot), row) in enumerate(zip(batch, axes, strict=True)):
            for a, (axis, panel) in enumerate(zip((2, 1, 0), row, strict=True)):
                values_slice = np.take(values, pivot[axis], axis=axis).T
                mask_slice = np.take(masks, pivot[axis], axis=axis).T
                panel.imshow(values_slice, origin="lower", cmap="gray", vmin=0.42, vmax=1.48, interpolation="nearest")
                panel.imshow(np.ma.masked_equal(mask_slice, 0), origin="lower", cmap=palette, alpha=0.46,
                             vmin=0.5, vmax=4.5, interpolation="nearest")
                panel.set(xticks=[], yticks=[])
                if r == 0:
                    panel.set_title(("Axial", "Coronal", "Sagittal")[a], fontsize=9)
                if a == 0:
                    panel.set_ylabel(subject, rotation=0, labelpad=34, va="center", fontsize=8)
        figure.savefig(directories / f"核群PET叠图_{ix // 19 + 1}.png", dpi=115)
        plt.close(figure)


def main():
    ids = read_table(CODE / "步骤05_分析数据/固定设置/cohort.csv").index
    etiv = read_json(RETURN / "几何/etiv_new.json")
    geometry = read_json(RETURN / "几何/geometry_new57.json")
    volumes_comparator = read_table(RETURN / "对照表/thomas_vs_aseg_new57.csv", "subject")
    native_features, macro_features, pet_rows, cases, missing = [], [], [], [], []
    assert sorted(key for group in MRI_GROUPS.values() for key in group) == sorted(LABELS)
    OUT.mkdir(parents=True, exist_ok=False)
    for sid in ids:
        subject = f"sub-{sid}"
        folder = RETURN / "核团" / subject
        values = volume_table(folder)
        np.testing.assert_allclose(
            [values[side]["Whole_thalamus"] for side in ("Left", "Right")],
            volumes_comparator.loc[subject, ["L_thalamus", "R_thalamus"]].to_numpy(float), rtol=0, atol=1e-6,
        )
        corrected = {key: sum(v[key] for v in values.values()) / etiv[subject] for key in LABELS}
        native_features.append({"study_id": sid, **corrected})
        macro_features.append({
            "study_id": sid, **{name: sum(corrected[key] for key in group) for name, group in MRI_GROUPS.items()},
        })
        nuclei = nib.load(folder / "ThalamicNuclei.v13.T1.mgz")
        pet = nib.load(FEATURES / subject / "PET/normalized_pet.nii.gz")
        intensity, masks, pivot, absent = grid_crop(nuclei, pet, geometry[subject]["T1.mgz"])
        missing.append(absent)
        for shift, labels in masks.items():
            rows, coloured = mask_result(intensity, labels, sid, shift)
            pet_rows.extend(rows)
            if shift == "primary":
                cases.append((sid, intensity, coloured, pivot))
    pet = pd.DataFrame(pet_rows)
    primary = pet[pet["shift"] == "primary"]
    assert len(primary) == 57 * 3 and primary[["left_voxels", "right_voxels"]].min().min() >= 25
    assert primary["coverage"].min() >= 0.95
    broad = primary.pivot(index="study_id", columns="region", values="suvr").loc[ids, list(PET_GROUPS)]
    whole = primary.groupby("study_id")["union_suvr"].first().loc[ids]
    old_definition = read_table(FEATURES / "pet_features.csv").loc[ids, "pet_supraGM__vns_thalamus"]
    atlas_sum = pd.DataFrame(macro_features).set_index("study_id").sum(axis=1)
    t1 = read_table(FEATURES / "t1_features.csv").loc[ids, "t1__t1_thalamus_volume"]
    qc = {
        "volume_tables_and_matching_hemisphere_stats": len(ids),
        "pet_label_projection": len(ids),
        "labels_with_soft_volume_but_no_native_hard_label": int(sum(missing)),
        "pet_union_correlation_with_aseg_pet": float(whole.corr(old_definition)),
        "pet_union_minus_aseg_pet_suvr": distribution(whole - old_definition),
        "atlas_volume_correlation_with_aseg_t1": float(atlas_sum.corr(t1)),
        "regional_grid_diagnostics": {},
    }
    for key in PET_GROUPS:
        subset = primary.loc[primary["region"] == key].set_index("study_id").loc[ids]
        shifted = pet.loc[pet["region"] == key].pivot(index="study_id", columns="shift", values="suvr").loc[ids]
        rest = shifted.drop(columns="primary")
        qc["regional_grid_diagnostics"][key] = {
            "valid_voxels": distribution(subset["valid_voxels"]),
            "left_voxels": distribution(subset["left_voxels"]),
            "right_voxels": distribution(subset["right_voxels"]),
            "minimum_coverage": float(subset["coverage"].min()),
            "minimum_correlation_across_1mm_shifts": float(rest.corrwith(subset["suvr"]).min()),
            "absolute_percent_changes_1mm_shifts": distribution(
                (100 * np.abs(rest.div(subset["suvr"], axis=0) - 1)).to_numpy().ravel()
            ),
        }
    pd.DataFrame(native_features).to_csv(OUT / "T1_nuclei_PRIVATE.csv", index=False)
    pd.DataFrame(macro_features).to_csv(OUT / "T1_groups_PRIVATE.csv", index=False)
    pet.to_csv(OUT / "PET_grid_checks_PRIVATE.csv", index=False)
    broad.rename_axis("study_id").to_csv(OUT / "PET_groups_PRIVATE.csv")
    folder = OUT / "质控"
    folder.mkdir()
    save_contacts(cases, folder)
    (OUT / "核团影像验收.json").write_text(json.dumps(qc, ensure_ascii=False, allow_nan=False, indent=2) + "\n")
    print(f"Checked {len(ids)} matched nuclei volume tables and physical-space label overlays.")


if __name__ == "__main__":
    main()
