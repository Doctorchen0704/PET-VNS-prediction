"""Regional effects under whole-brain normalization on the frozen cohort."""

import argparse
import json
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

import reference_statistics as audit

ROOT = Path(__file__).resolve().parents[3]
R = ROOT / '重建后分析_20261123'
IN = R / '结果/02_分析输入'


def main(output):
    x=audit.indexed(IN/'predictors.csv')
    c=audit.indexed(IN/'clinical.csv').loc[x.index]
    m=audit.indexed(R/'结果/04_空间与形态/mri_acquisition_private.csv').loc[x.index,'mri_device']
    y=c.responder_12m.to_numpy()
    d=np.c_[np.ones(len(y)),y,c.age_at_implant_years,c.sex.eq('male'),c.epilepsy_duration_reported_years,
            np.log1p(c.baseline_monthly_frequency),c.mri_lesional_status.eq('lesional'),
            c.scanner.eq('Biograph Vision 600'),m.eq('Philips 3T'),m.eq('UIH 5T')]
    regions=list(x.filter(regex='^pet_supraGM__vns_'));assert len(regions)==6
    refs=[json.loads((R/'回传数据/04_特征'/f'sub-{i}/PET/pet_features.json').read_text())['qc']['normalization']['reference_means'] for i in x.index]
    vals=x[regions].to_numpy()*np.array([r['supraGM']/r['wholeBrain'] for r in refs])[:,None]
    fits=audit.fit(d,vals,y);ps=audit.permutation_check(d,vals,(c.scanner+'_'+m).to_numpy())
    report={n:{'d':float(f[1]),'ci':f[2:4].tolist(),'p_maxT':float(p)} for n,f,p in zip(regions,fits,ps)}
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2, allow_nan=False) + '\n', encoding='utf-8')


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    with threadpool_limits(limits=1):
        main(parser.parse_args().out)
