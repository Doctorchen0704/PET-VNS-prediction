"""Reproduce the additional aggregate scanner evaluations for Supplementary Table S4."""
import argparse
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[3]
SRC = ROOT / '复现与补充分析_20261117/输入/交接代码/步骤07_预测与作图/数值内核/src'
sys.path.insert(0, str(SRC))
from pet_vns_prediction import paper_settings, validation, workflow

DATA = ROOT / '重建后分析_20261123/结果'
OUTPUT = Path(__file__).resolve().parent.parent / 'scanner_evaluation.json'


def read(name):
    return json.loads((DATA / name).read_text())


def performance(y, p):
    comparison = p[y == 1, None] - p[y == 0][None, :]
    auc = np.mean((comparison > 0) + 0.5 * (comparison == 0))
    return np.array([auc, np.mean((p - y) ** 2)])


def paired(y, p, q, stratified):
    rng = np.random.default_rng(20260910)
    samples = []
    positive, negative = np.flatnonzero(y == 1), np.flatnonzero(y == 0)
    for _ in range(2000):
        if stratified:
            ix = np.r_[rng.choice(negative, len(negative)), rng.choice(positive, len(positive))]
        else:
            ix = rng.integers(0, len(y), len(y))
        if len(set(y[ix])) == 2:
            samples.append(performance(y[ix], q[ix]) - performance(y[ix], p[ix]))
    ct, cpt = performance(y, p), performance(y, q)
    np.testing.assert_allclose([ct[0], cpt[0]], [roc_auc_score(y, p), roc_auc_score(y, q)])
    return {'CT': ct.tolist(), 'CPT': cpt.tolist(), 'delta': (cpt - ct).tolist(),
            'ci': np.quantile(samples, [.025, .975], axis=0).T.tolist(),
            'n': len(y), 'responders': int(y.sum()), 'valid_draws': len(samples)}


def main(output):
    frozen = read('02_分析输入/model_input.json')
    saved = read('22_双设备四模型/predictions_PRIVATE.json')
    ids = frozen['study_ids']
    assert ids == saved['participant_ids']
    x, y = pd.DataFrame(frozen['x'], index=ids), pd.Series(frozen['y'], index=ids)
    scanners = pd.read_csv(DATA/'02_分析输入/metadata.csv').set_index('study_id').loc[ids, 'scanner']
    s = paper_settings()
    probs = {k: np.asarray(v) for k,v in saved['predictions'].items()}
    per_rep = {k: np.array([performance(y.to_numpy(), row) for row in v]) for k,v in probs.items()}
    repeat_gain = per_rep['CPT'] - per_rep['CT']
    result = {'cv_repeat_mean': {k: v.mean(0).tolist() for k,v in per_rep.items()},
              'repeat_auc_gain': [float(repeat_gain[:,0].mean()), float(repeat_gain[:,0].min()), float(repeat_gain[:,0].max())],
              'repeats_with_improved_auc_and_brier': int(((repeat_gain[:,0]>0)&(repeat_gain[:,1]<0)).sum()),
              'within_scanner_from_jointly_trained_full_cohort_oof': {}, 'heldout_scanner': {}}
    cols = {'C': list(s.clinical), 'CT': list(s.clinical+s.t1),
            'CP': list(s.clinical+s.pet), 'CPT': list(s.clinical+s.pet+s.t1)}
    # Use the original kernel's column order for each stored comparison.
    cols.update({k:list(v) for k,v in s.model_columns().items() if k in cols})
    for direction, name in enumerate(("Biograph HiRes", "Biograph Vision 600")):
        tr, te = np.flatnonzero(scanners.ne(name)), np.flatnonzero(scanners.eq(name))
        assert len(tr) and len(te)
        yy = y.iloc[te].to_numpy()
        result['within_scanner_from_jointly_trained_full_cohort_oof'][name] = paired(
            yy, probs['CT'].mean(0)[te], probs['CPT'].mean(0)[te], True)
        # Inner plan uses only training patients and outcomes. Zero placeholders mask all test labels.
        inner_seed = s.seed+7000+direction
        inner = validation.grouped_inner_plan(y.iloc[tr], tr, inner_seed)
        plan = dict(repeat=0, fold=0, train=list(range(len(tr))), test=list(range(len(tr),len(ids))),
                    inner_seed=inner_seed, inner=inner)
        xx = x.iloc[np.r_[tr,te]]
        training_labels = pd.Series(np.r_[y.iloc[tr].to_numpy(),np.zeros(len(te),int)],index=xx.index)
        scores, cals = {}, {}
        for model, fields in cols.items():
            audit = []
            with threadpool_limits(1):
                p, _ = workflow.corrected_outer(xx, training_labels, fields, s, plan, model, audit, lambda: None)
            assert audit and all(not set(e['fit_rows']).intersection(plan['test']) for e in audit)
            p=np.array(p)
            scores[model]=p
            cals[model]=validation.measures(yy,p,s.clip)
        cell = paired(yy, scores['CT'], scores['CPT'], False)
        cell['calibration']={k:v for k,v in cals.items() if k in ('CT','CPT')}
        result['heldout_scanner'][name]=cell
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=OUTPUT)
    main(parser.parse_args().out)
