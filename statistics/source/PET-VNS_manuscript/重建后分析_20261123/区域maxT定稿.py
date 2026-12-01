"""Run the same scanner-blocked maxT procedure for every retained regional family."""

import numpy as np
import pandas as pd
from scipy.stats import t

from 丘脑核团05mm import inputs, read_table, nmf_run
from 同区及设备 import FEATURES, matched, design_matrices


RESULT = nmf_run.RESULT
# Treat numerical ties at the boundary as exceedances.
T_TOLERANCE = 1e-10
T1_COLUMNS = (
    "t1__t1_thalamus_volume", "t1__t1_cingulate_thickness", "t1__t1_insula_operculum_thickness",
    "t1__t1_medial_temporal_volume", "t1__t1_striatopallidal_volume", "t1__t1_sensorimotor_thickness",
)


def fit_block(frame, adjustment, design, y, permutations, family_max):
    x = frame.to_numpy(float)
    assert np.linalg.matrix_rank(design) == design.shape[1]
    df = len(y) - design.shape[1]
    inv = np.linalg.pinv(design)
    leverage = np.einsum("ij,ji->i", design, inv)
    squared_weights = (inv[1] / (1 - leverage))**2

    def fit_t(data):
        coef = inv @ data
        residual = data - design @ coef
        se = np.sqrt(np.einsum("i,...ij->...j", squared_weights, residual**2))
        return coef[..., 1, :], se, coef[..., 1, :] / se

    beta, se, observed = fit_t(x)
    assert np.isfinite(observed).all()
    sd = matched.pooled_sd(x, y)
    bound = t.ppf(.975, df) * se
    reduced = np.delete(design, 1, axis=1)
    fitted_null = reduced @ np.linalg.lstsq(reduced, x, rcond=None)[0]
    error = x - fitted_null
    count = np.ones(x.shape[1], dtype=int)
    for start in range(0, len(permutations), 768):
        selection = slice(start, start + 768)
        simulated = np.abs(fit_t(fitted_null + error[permutations[selection]])[2])
        family_max[selection] = np.maximum(family_max[selection], simulated.max(axis=1))
        count += (simulated >= abs(observed) - T_TOLERANCE).sum(axis=0)
    return pd.DataFrame({"region": list(frame), "adjustment": adjustment, "n": len(y), "df": df,
                         "adjusted_difference": beta, "standardized_difference": beta / sd,
                         "standardized_CI95_low": (beta - bound) / sd, "standardized_CI95_high": (beta + bound) / sd,
                         "t_HC3": observed, "p_HC3_for_audit": 2 * t.sf(np.abs(observed), df),
                         "p_permutation": count / (len(permutations) + 1)})


def max_t_family(blocks, y, permutations):
    family_max = np.zeros(len(permutations))
    table = pd.concat([fit_block(f, name, model, y, permutations, family_max)
                       for f, name, model in blocks], ignore_index=True)
    assert np.isfinite(family_max).all()
    distribution = np.sort(family_max)
    table["p_maxT"] = (1 + len(distribution) - distribution.searchsorted(table["t_HC3"].abs() - T_TOLERANCE)) / (1 + len(distribution))
    table["family_tests"] = len(table)
    assert table["p_maxT"].ge(table["p_permutation"]).all()
    return table, family_max


def six_region_families(x, y, metadata, mri, six):
    base, joint = design_matrices(x, metadata, mri, y)
    t1 = x[list(T1_COLUMNS)]
    t1 = (t1 - t1.mean(axis=0)) / t1.std(axis=0, ddof=0)
    phenotypes = metadata[["epilepsy_type", "etiology_group"]]
    kind = np.column_stack([phenotypes["epilepsy_type"].eq(k) for k in ("focal", "combined_generalized_and_focal")])
    cause = np.column_stack([phenotypes["etiology_group"].eq(k) for k in ("structural", "other_known")])
    morph = [(six, "clinical5", base[:, :-1])]
    morph += [(six[[name]], "clinical5_scanner_t1", np.c_[base, t1[column]])
              for name, column in zip(six.columns, T1_COLUMNS, strict=True)]
    return base, joint, {
        "六组主分析": [(six, "clinical5_scanner", base)],
        "六组双设备": [(six, "clinical5_pet_and_mri_equipment", joint)],
        "形态学家族12项": morph,
        "扩展临床家族18项": [(six, "base_plus_epilepsy_type", np.c_[base, kind]),
                            (six, "base_plus_etiology3", np.c_[base, cause]),
                            (six, "base_plus_epilepsy_type_and_etiology3", np.c_[base, kind, cause])],
    }
