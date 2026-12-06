"""Ordered pilot; require repeated native deliveries, retain every failure."""
import json
from pathlib import Path
from .trial import run
from .audit import audit
root=Path(__file__).resolve().parents[1]/'data'/'expert_sushi_pilot'
if __name__=='__main__':
    for mode in ('fixed','dynamic','multi'):
        for seed in (42,43):
            before=set(root.iterdir())
            run(root,mode,seed,20000)
            folder,=set(root.iterdir())-before
            a=audit(folder)
            (folder/'efficiency.json').write_text(json.dumps(a,indent=2))
            if not a['natural'] or a['score']['deliveries']<2:
                raise RuntimeError('full-game multiple-delivery gate failed '+str(folder))
