"""Run the original restricted maxT procedure with an input-checked resumable output directory."""
import argparse
from contextlib import contextmanager
import hashlib
import json
import os
from pathlib import Path
import sys

import numpy as np
from threadpoolctl import threadpool_limits
ROOT = Path(__file__).resolve().parents[3]
CODE = ROOT / '重建后分析_20261123'
sys.path[:0]=[str(CODE/'双设备定稿'),str(CODE)]
import 区域双设备定稿 as original


def feed(h, value):
    data = value if isinstance(value,bytes) else value.encode('utf-8')
    h.update(len(data).to_bytes(8,'big')); h.update(data)


def numeric(h,value):
    value=np.ascontiguousarray(value,dtype='<f8')
    feed(h,str(value.shape)); feed(h,value.tobytes())


def fingerprint(draws):
    h=hashlib.sha256()
    feed(h,f'{draws}/{original.SEED}/{original.BATCH}/{np.__version__}')
    for component in (Path(__file__), Path(original.__file__), Path(original.original.__file__)):
        feed(h,component.read_bytes())
    for y,blocks,families in original.families():
        numeric(h,y); feed(h,json.dumps(blocks.tolist(),ensure_ascii=False))
        for family,specifications in families.items():
            feed(h,family)
            for frame,adjustment,design in specifications:
                feed(h,adjustment);feed(h,json.dumps(frame.index.tolist(),ensure_ascii=False))
                feed(h,json.dumps(frame.columns.tolist(),ensure_ascii=False))
                numeric(h,frame);numeric(h,design)
    return h.hexdigest()


@contextmanager
def locked(directory):
    # macOS/Linux. An advisory file lock is released by the OS on interruption.
    import fcntl
    with (directory/'.run.lock').open('a') as handle:
        fcntl.flock(handle,fcntl.LOCK_EX|fcntl.LOCK_NB)
        try:yield
        finally:fcntl.flock(handle,fcntl.LOCK_UN)


def main(directory,draws):
    if draws<1:raise ValueError('The number of draws must be positive.')
    directory.mkdir(parents=True,exist_ok=True)
    with locked(directory), threadpool_limits(1):
        marker=directory/'input_fingerprint.json'
        current={'sha256':fingerprint(draws),'draws':draws,'seed':original.SEED,'batch':original.BATCH}
        if marker.exists():
            if json.loads(marker.read_text()) != current:
                raise ValueError('Checkpoint inputs or computation changed. Use a fresh destination.')
        else:
            if any(p.name!='.run.lock' for p in directory.iterdir()):
                raise ValueError('The destination has pre-existing output of unknown provenance.')
            tmp=marker.with_suffix('.tmp');tmp.write_text(json.dumps(current,indent=2)+'\n');os.replace(tmp,marker)
        original.run(draws,directory)


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('directory',type=Path);cli.add_argument('--draws',type=int,default=1_000_000)
    args=cli.parse_args()
    main(args.directory,args.draws)
