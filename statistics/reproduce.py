"""Run the PET-VNS statistical analyses in a private working copy."""
import argparse
import os
from pathlib import Path
from shutil import copy2, copytree
import subprocess
import sys

ROOT = Path(__file__).resolve().parent
SOURCE = ROOT / "source"
M = Path("PET-VNS_manuscript")
R = M / "重建后分析_20261123"
A = R / "双设备定稿"
F = M / "复现与补充分析_20261117"
S = M / "version6/作者材料/分析代码"
DATA = R / "结果"
FEATURES = R / "回传数据/04_特征"
PREPARED = DATA / "05_原四模型/01_准备及拟合"
STABILITY_INPUT = Path("代码/步骤06_08_09_关联与扩展/输入")

REQUIRED = (
    *(DATA / "02_分析输入" / name for name in (
        "predictors.csv", "outcomes.csv", "metadata.csv", "clinical.csv", "model_input.json",
    )),
    DATA / "04_空间与形态/mri_acquisition_private.csv",
    DATA / "11_丘脑核团/T1_nuclei_PRIVATE.csv",
    *(PREPARED / name for name in (
        "preflight.json", "protocol.json", "freeze_manifest.json",
        "frozen_splits_joint_inner_PRIVATE.json", "training_cell_audit_PRIVATE.json",
        "inputs/model_input_PRIVATE.json", "inputs/scanner_metadata_PRIVATE.json",
    )),
    *(FEATURES / name for name in ("roi82.csv", "roi82_valid_voxels.csv", "pet_features.csv")),
    R / "回传数据/几何/etiv_new.json",
    R / "回传数据_核团05mm/nuclei_05mm_long.csv",
    R / "回传数据_核团05mm/native_reference.csv",
)
OPTIONAL = (
    STABILITY_INPUT / "draws_freeze_PRIVATE.json",
    STABILITY_INPUT / "stability_fit_probabilities.npz",
)
CACHED = (
    DATA / "10_双设备敏感性/CT",
    DATA / "10_双设备敏感性/CPT",
    DATA / "17_全脑PET预测贡献/folds_PRIVATE",
    DATA / "22_双设备四模型/predictions_PRIVATE.json",
    DATA / "06_设备敏感性/GE_分折及拟合",
    DATA / "05_原四模型/02_汇总/predictions_PRIVATE.json",
)
WORKFLOWS = (
    "regional", "diagnosis", "matched-anatomy", "fit-ct", "fit-cpt",
    "prediction", "atlas", "scanners", "scanner-subset", "whole-brain-regional",
    "whole-brain-prediction", "stability",
)


def prepare(existing, destination, copy_cached_fits):
    existing, destination = existing.resolve(), destination.resolve()
    if destination.exists():
        raise FileExistsError(f"Choose a new working directory: {destination}")
    if ROOT == destination or ROOT in destination.parents or existing in destination.parents:
        raise ValueError("Use a new private directory outside both the release and input project.")
    inputs = list(REQUIRED)
    for pattern in (
        str(FEATURES / "sub-*/PET/pet_features.json"),
        str(R / "回传数据/核团/sub-*/ThalamicNuclei.v13.T1.volumes.txt"),
        str(R / "回传数据/核团/sub-*/thalamic-nuclei.lh.v13.T1.stats"),
        str(R / "回传数据/核团/sub-*/thalamic-nuclei.rh.v13.T1.stats"),
    ):
        matches = sorted(existing.glob(pattern))
        if len(matches) != 57:
            raise ValueError(f"Expected 57 files matching {pattern}, found {len(matches)}")
        inputs.extend(p.relative_to(existing) for p in matches)
    missing = [p for p in inputs if not (existing / p).is_file()]
    if missing:
        raise FileNotFoundError("Missing frozen inputs:\n" + "\n".join(map(str, missing)))
    inputs.extend(p for p in OPTIONAL if (existing / p).is_file())
    if copy_cached_fits:
        inputs.extend(p for p in CACHED if (existing / p).exists())

    destination.mkdir(mode=0o700, parents=True)
    copytree(SOURCE, destination, dirs_exist_ok=True, ignore=lambda _, names: {"__pycache__"} & set(names))
    for rel in inputs:
        new = destination / rel
        new.parent.mkdir(parents=True, exist_ok=True)
        if (existing / rel).is_dir():
            copytree(existing / rel, new, ignore=lambda _, names: {n for n in names if n.startswith(".")})
        else:
            copy2(existing / rel, new)
    print(f"Prepared private workspace: {destination}")


def invoke(work, path, *args, binary=None):
    env = {**os.environ,
           "PYTHONDONTWRITEBYTECODE": "1",
           "PYTHONPATH": os.pathsep.join(str(work / p) for p in (R, A)),
           "MPLBACKEND": "Agg"}
    code = [str(work / path)] if binary is None else ["-c", binary]
    subprocess.run([sys.executable, *code, *(str(a) for a in args)],
                   cwd=work / M, env=env, check=True)


def run(args):
    work = args.workspace.resolve()
    if not (work / A / "区域双设备定稿.py").is_file():
        raise FileNotFoundError("Use a private workspace created by the prepare command.")
    reports = work / "reports"
    output = args.out.resolve() if args.out else None
    n_workers = str(args.workers)
    command = args.analysis
    if command == "regional":
        invoke(work, S / "checked_permutations.py", output or reports / "regional", "--draws", args.draws)
    elif command == "diagnosis":
        invoke(work, A / "诊断分组复核.py", "--out", output or reports / "diagnosis.json")
    elif command == "matched-anatomy":
        script = """
from pathlib import Path
import sys
from threadpoolctl import threadpool_limits
from 同区及设备 import INPUT, RESULT, design_matrices, matched_regions, read_table

out = Path(sys.argv[1])
out.mkdir(parents=True, exist_ok=True)
x = read_table(INPUT / "predictors.csv")
meta = read_table(INPUT / "metadata.csv").loc[x.index]
mri = read_table(RESULT / "04_空间与形态/mri_acquisition_private.csv").loc[x.index]
y = read_table(INPUT / "outcomes.csv").loc[x.index,"responder_12m"].to_numpy(int)
with threadpool_limits(1):
    matched_regions(x, meta, mri, y, design_matrices(x, meta, mri, y)[1], out)
"""
        invoke(work, None, output or reports / "matched_anatomy", binary=script)
    elif command in {"fit-ct", "fit-cpt"}:
        model = command.removeprefix("fit-").upper()
        invoke(work, None, model, binary="import 同区及设备 as m; m.dual.main()")
    elif command == "atlas":
        invoke(work, R / "全脑PET预测贡献.py", args.atlas_stage, "--workers", n_workers)
    elif command == "prediction":
        # The atlas core supplies the clinical and six-region PET folds used by Table 2.
        invoke(work, R / "全脑PET预测贡献.py", "core", "--workers", n_workers)
        invoke(work, A / "双设备四模型.py", "--out", output or work / DATA / "22_双设备四模型",
               "--workers", n_workers)
    elif command == "scanners":
        invoke(work, S / "scanner_evaluation.py", "--out", output or reports / "scanners.json")
    elif command == "whole-brain-regional":
        invoke(work, S / "whole_brain_reference.py", "--out", output or reports / "whole_brain_regional.json")
    elif command == "whole-brain-prediction":
        invoke(work, S / "whole_brain_prediction.py", "--out", output or reports / "whole_brain_prediction.json",
               "--workers", n_workers)
    elif command == "scanner-subset":
        invoke(work, None, args.subset_stage, binary="import 同区及设备 as m; m.ge.main()")
    elif command == "stability":
        invoke(work, R / "重算开发稳定性.py")


def smoke():
    script = """
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

import 区域maxT定稿 as stats
from 区域双设备定稿 import shuffles

with threadpool_limits(1):
    rng = np.random.default_rng(1601)
    y = np.repeat([0, 1], 8)
    blocks = np.tile(np.repeat([0, 1], 4), 2)
    for _ in range(5):
        design = np.c_[np.ones(len(y)), y, rng.normal(size=len(y))]
        frame = pd.DataFrame({"example": rng.normal(size=len(y))})
        identity = np.arange(len(y))[None, :]
        result, _ = stats.max_t_family([(frame, "example", design)], y, identity)
        assert result.p_permutation.iloc[0] == result.p_maxT.iloc[0] == 1
    assignments = shuffles(blocks, rng, 256)
    assert np.all(blocks[assignments] == blocks)
    assert np.all(np.sort(assignments, axis=1) == np.arange(len(y)))
    result, _ = stats.max_t_family([(frame, "example", design)], y, assignments)
    assert 0 < result.p_permutation.iloc[0] <= result.p_maxT.iloc[0] <= 1
print("Synthetic scanner-blocked maxT check passed.")
"""
    invoke(SOURCE, None, binary=script)


def main():
    if not __debug__:
        raise RuntimeError("Run with assertions enabled.")
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    prep = sub.add_parser("prepare", help="Copy authorized frozen inputs to a new private workspace")
    prep.add_argument("--input-project", type=Path, required=True)
    prep.add_argument("--workspace", type=Path, required=True)
    prep.add_argument("--cached-fits", action="store_true", help="Also copy available archived fit records")
    sub.add_parser("smoke", help="Check the maxT implementation using synthetic data")
    go = sub.add_parser("run", help="Run one analysis in an authorized private workspace")
    go.add_argument("analysis", choices=WORKFLOWS)
    go.add_argument("--workspace", type=Path, required=True)
    go.add_argument("--out", type=Path)
    go.add_argument("--draws", type=int, default=1_000_000, help="Monte Carlo draws for the regional analysis")
    go.add_argument("--workers", type=int, default=4)
    go.add_argument("--atlas-stage", choices=("core", "all"), default="all")
    go.add_argument("--subset-stage", choices=("prepare", "CT", "CPT", "report"), default="report")
    args = parser.parse_args()
    if args.command == "prepare":
        prepare(args.input_project, args.workspace, args.cached_fits)
    elif args.command == "smoke":
        smoke()
    else:
        if args.draws < 1 or args.workers < 1:
            parser.error("Use positive counts for permutations and workers.")
        run(args)


if __name__ == "__main__":
    main()
