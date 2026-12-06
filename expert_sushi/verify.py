"""Bounded-memory verification for long Survival recordings."""
import gzip
import json
from pathlib import Path
import numpy as np
from oc2rl.encoder import encode
from oc2rl.env import observation_space,to_dict
from expert_sushi.support.contract import validate_rows

def verify(rec):
    rec=Path(rec)
    meta=json.loads((rec/'meta.json').read_text())
    space=observation_space()
    previous=None
    with gzip.open(rec/'steps.jsonl.gz','rt',encoding='utf8') as raw:
        for i,line in enumerate(raw):
            row=json.loads(line)
            if row['step']!=i:raise ValueError(f'nonconsecutive step {i}')
            encoded=encode(row['snapshot'])
            obs=to_dict(encoded)
            if encoded.warnings or not space.contains(obs) or not all(np.isfinite(a).all() for a in obs.values()):
                raise ValueError(f'invalid encoded state {i}')
            for name in ('order','chef','station','loose'):
                mask=obs[name+'_mask']
                if not np.isin(mask,[0,1]).all() or any((obs[name+'_'+kind][mask==0]!=0).any() for kind in ('nums','codes')):
                    raise ValueError(f'invalid {name} mask {i}')
            if previous is not None:
                # validate_rows checks local numbering. Global indices were checked above.
                end=meta['end'] if row['actions'] is None else 'stopped'
                validate_rows([dict(previous,step=0),dict(row,step=1)],dict(meta,end=end))
                if previous['actions'] is None:raise ValueError('transition crosses end')
            previous=row
    if previous is None or i<1 or previous['actions'] is not None:raise ValueError('unclosed trajectory')
    if meta['end']=='done' and previous['snapshot']['flow']['inRound']:raise ValueError('missing native terminal')
    return i+1
