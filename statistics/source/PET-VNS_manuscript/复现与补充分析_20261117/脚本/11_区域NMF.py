"""Fit positive regional matrices in one cohort, or on the training data of a split."""

from dataclasses import dataclass
import json
from pathlib import Path
import warnings

import numpy as np
import pandas as pd
from sklearn.decomposition import NMF
from sklearn.exceptions import ConvergenceWarning
from threadpoolctl import threadpool_limits


def positive_matrices(blocks):
    matrices = tuple(np.asarray(block, dtype=float) for block in blocks)
    if not matrices or any(
        m.ndim != 2 or not m.size or not np.isfinite(m).all() or np.any(m <= 0)
        for m in matrices
    ):
        raise ValueError("Expected nonempty matrices of finite, positive measurements")
    if len({len(m) for m in matrices}) != 1:
        raise ValueError("Modality blocks must have the same patients in the same order")
    return matrices


@dataclass
class RegionalFactors:
    model: NMF
    scales: tuple
    winning_start: str
    converged_starts: int

    @property
    def loadings(self):
        loadings = self.model.components_
        return loadings / loadings.sum(axis=1, keepdims=True)

    def transform(self, blocks):
        matrices = positive_matrices(blocks)
        if [m.shape[1] for m in matrices] != [len(scale) for scale in self.scales]:
            raise ValueError("Projection requires the same modality and regional order as training")
        data = np.column_stack([m / s for m, s in zip(matrices, self.scales, strict=True)])
        with warnings.catch_warnings():
            warnings.simplefilter("error", ConvergenceWarning)
            raw_scores = self.model.transform(data)
        return raw_scores * self.model.components_.sum(axis=1)


def fit_nmf(train_blocks, rank, *, max_iter=8000):
    """Estimate feature scales and the components using training images only."""
    blocks = positive_matrices(train_blocks)
    medians = tuple(np.median(block, axis=0) for block in blocks)
    scales = medians
    if len(blocks) > 1:
        ratios = [block / median for block, median in zip(blocks, medians, strict=True)]
        dispersion = [
            np.sqrt(np.mean((block - block.mean(axis=0)) ** 2))
            for block in ratios
        ]
        if any(value <= 0 for value in dispersion):
            raise ValueError("Joint NMF requires variation across patients in each modality")
        scales = tuple(median * value for median, value in zip(medians, dispersion, strict=True))
    data = np.column_stack([m / s for m, s in zip(blocks, scales, strict=True)])
    starts = [("nndsvda", 0), ("random", 20261117), ("random", 20261118), ("random", 20261119)]
    converged = []
    for init, seed in starts:
        model = NMF(
            n_components=rank, init=init, solver="cd", beta_loss="frobenius",
            max_iter=max_iter, tol=1e-5, random_state=seed,
        )
        with warnings.catch_warnings():
            warnings.simplefilter("error", ConvergenceWarning)
            try:
                model.fit(data)
            except ConvergenceWarning:
                continue
        if np.all(model.components_.sum(axis=1) > 0):
            converged.append((model, f"{init}:{seed}"))
    if not converged:
        raise RuntimeError("No start reached the NMF convergence criteria")
    model, start = min(converged, key=lambda candidate: candidate[0].reconstruction_err_)
    return RegionalFactors(model, scales, start, len(converged))


def smoke_test():
    result = Path(__file__).resolve().parents[1] / "结果"
    pet = pd.read_csv(result / "01_影像特征/roi82.csv", dtype={"study_id": str}).set_index("study_id")
    t1 = pd.read_csv(result / "04_空间与形态/t1_82_private.csv", dtype={"study_id": str}).set_index("study_id")
    if not pet.index.is_unique or not pet.index.equals(t1.index) or not pet.columns.equals(t1.columns):
        raise ValueError("The imaging views must have the same unique patient and ROI labels")
    order = np.random.default_rng(20261117).permutation(len(pet))
    train, test = order[:45], order[45:]
    checks = []
    with threadpool_limits(limits=1):
        for label, blocks in (("PET", (pet.to_numpy(),)), ("PET_T1", (pet.to_numpy(), t1.to_numpy()))):
            fitted = fit_nmf([block[train] for block in blocks], rank=2)
            score = fitted.transform([block[test] for block in blocks])
            if score.shape != (len(test), 2) or not np.isfinite(score).all() or np.any(score < 0):
                raise ValueError("Invalid projected factor weights")
            checks.append({
                "mode": label, "rank": 2, "n_train": len(train), "n_projected": len(test),
                "n_features": fitted.loadings.shape[1],
                "converged_starts": fitted.converged_starts,
                "winning_start": fitted.winning_start, "iterations": fitted.model.n_iter_,
            })
    print(json.dumps({"check": "fit_and_fixed_basis_projection", "outcomes_read": False, "runs": checks}, indent=2))


if __name__ == "__main__":
    smoke_test()
