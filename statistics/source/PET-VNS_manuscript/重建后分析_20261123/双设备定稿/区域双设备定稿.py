"""Recompute the retained regional families using blockwise random maxT permutations."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

import 区域maxT定稿 as original
from 同区及设备 import design_matrices

SEED = 110724
BATCH = 10000
OUT = original.RESULT / "21_双设备百万maxT"


def families():
    frames, _, _, _, _, _, _, metadata, mri, groups = original.inputs()
    ids = frames["PET"].index
    x = original.read_table(original.nmf_run.INPUT / "predictors.csv").loc[ids]
    y = original.read_table(original.nmf_run.INPUT / "outcomes.csv").loc[ids, "responder_12m"].to_numpy()
    assert len(y) == 57 and int(y.sum()) == 32
    base, joint = design_matrices(x, metadata, mri, y)
    six = x[["pet_supraGM__vns_" + label for label in (
        "thalamus", "cingulate", "insula_frontal_operculum", "limbic_medial_temporal",
        "striatopallidal", "sensorimotor",
    )]]
    _, _, old = original.six_region_families(x, y, metadata, mri, six)
    ext = [(f, name, np.c_[joint, d[:, base.shape[1]:]]) for f, name, d in old["扩展临床家族18项"]]
    morph = [(f, "clinical5_dual_t1", np.c_[joint, d[:, -1]]) for f, _, d in old["形态学家族12项"][1:]]
    rois, counts = (original.read_table(original.FEATURES / name).loc[ids] for name in ("roi82.csv", "roi82_valid_voxels.csv"))
    atlas = pd.DataFrame({c[2:]: original.matched.bilateral(rois, counts, c[2:]) for c in rois if c.startswith("L_")}, index=ids)
    np.testing.assert_allclose(atlas["thalamus"], six.iloc[:, 0], rtol=1e-11)
    assert atlas.shape == (57, 41)
    full = {
        "primary_regions": [(six, "clinical5_pet_and_mri_equipment", joint)],
        "pet_scanner_only": [(six, "clinical5_scanner", base)],
        "without_scanner_covariates": [(six, "clinical5", base[:, :-1])],
        "morphometry_adjusted": morph,
        "extended_clinical": ext,
        "atlas_41_uptake": [(atlas, "pet_and_mri_scanners", joint)],
        "nuclei_25_uptake": [(frames["PET"], "pet_and_mri_scanners", joint)],
        "nuclei_25_volume": [(frames["T1"], "pet_and_mri_scanners", joint)],
    }
    ge = mri["mri_device"].eq("GE 3T").to_numpy()
    return [(y, groups.to_numpy(), full),
            (y[ge], groups.to_numpy()[ge], {"ge3t_subset": [(six.loc[ge], "GE3T", base[ge])]})]


def shuffles(groups, rng, n):
    assignments = np.tile(np.arange(len(groups), dtype=np.int16), (n, 1))
    for label in np.unique(groups):
        ix = np.flatnonzero(groups == label)
        assignments[:, ix] = ix[np.argsort(rng.random((n, len(ix))), axis=1)]
    assert np.all(groups[assignments] == groups)
    return assignments


def run(draws, out):
    out.mkdir(parents=True, exist_ok=True)
    state_path = out / "checkpoint.json"
    data = families()
    state = json.loads(state_path.read_text()) if state_path.exists() else {"done": 0, "seed": SEED, "draws": draws, "batches": [], "counts": {}}
    assert state["seed"] == SEED and state["draws"] == draws
    templates = {}
    for start in range(0, draws, BATCH):
        if start < state["done"]:
            continue
        take = min(BATCH, draws - start)
        for j, (y, groups, names) in enumerate(data):
            p = shuffles(groups, np.random.default_rng(np.random.SeedSequence([SEED, start // BATCH, j])), take)
            for name, specifications in names.items():
                result, _ = original.max_t_family(specifications, y, p)
                templates[name] = result
                b = np.rint(result[["p_permutation", "p_maxT"]].to_numpy() * (take + 1) - 1).astype(int)
                assert (b >= 0).all() and (b <= take).all()
                state["counts"][name] = (np.asarray(state["counts"].get(name, 0)) + b).tolist()
        state["done"] = start + take
        state["batches"].append(take)
        tmp = state_path.with_suffix(".tmp")
        tmp.write_text(json.dumps(state, ensure_ascii=False))
        tmp.replace(state_path)
        if state["done"] % 100000 == 0 or state["done"] == draws:
            print(f"Completed {state['done']:,}/{draws:,}", flush=True)
    assert state["done"] == draws
    for j, (y, groups, names) in enumerate(data):
        for name, specifications in names.items():
            if name not in templates:
                templates[name], _ = original.max_t_family(specifications, y, shuffles(groups, np.random.default_rng(0), 1))
            frame = templates[name]
            counts = np.asarray(state["counts"][name])
            frame[["p_permutation", "p_maxT"]] = (counts + 1) / (draws + 1)
            frame["random_permutations"] = draws
            frame.to_csv(out / f"{name}.csv", index=False)
    print({n: int(f.p_maxT.lt(.05).sum()) for n, f in templates.items()}, flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--draws", type=int, default=1_000_000)
    cli.add_argument("--out", type=Path, default=OUT)
    args = cli.parse_args()
    if args.draws <= 0:
        cli.error("--draws must be positive")
    with threadpool_limits(limits=1):
        run(args.draws, args.out)
