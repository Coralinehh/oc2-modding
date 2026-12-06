"""Windows Story 1-2 batch recorder. Stop after an episode by creating PAUSE."""
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
from contextlib import contextmanager

PROJECT = Path(__file__).resolve().parents[1]
PILOT = PROJECT/'data'/'expert_sushi_pilot'
DEFAULT = PROJECT/'data'/'expert_sushi_formal'
BASELINE = ('multi_42_1796563470349136000','multi_43_1796563859325893400')

def write(path, text):
    tmp=path.with_suffix(path.suffix+'.tmp')
    tmp.write_text(text,encoding='utf8')
    os.replace(tmp,path)

def read(path):
    return json.loads(path.read_text(encoding='utf-8-sig'))

@contextmanager
def single_writer(root):
    import msvcrt
    with (root/'collection.lock').open('a+b') as f:
        if f.tell()==0:
            f.write(b'0');f.flush()
        f.seek(0);msvcrt.locking(f.fileno(),msvcrt.LK_NBLCK,1)
        try:yield
        finally:
            f.seek(0);msvcrt.locking(f.fileno(),msvcrt.LK_UNLCK,1)

def inspect(folder,prior):
    from .audit import audit
    from .verify import verify
    result=read(folder/'result.json')
    raw=Path(result['raw'])
    meta=read(raw/'meta.json')
    steps=verify(raw)-1
    assert steps==meta['transitions']==result['steps']
    stats=audit(folder);deliveries=result['score']['deliveries']
    assert sum(x[1] for x in result['deliveries'])==deliveries
    ok=result['mode']=='multi' and result['natural'] and not result['truncated'] and meta['end']=='done' and deliveries>=2
    with (raw/'steps.jsonl.gz').open('rb') as f:sha=hashlib.file_digest(f,'sha256').hexdigest()
    row=dict(episode=folder.name,seed=result['seed'],source='pilot' if prior else 'formal',verified=bool(ok),steps=steps,score=result['score']['total'],orders=deliveries,orders_per_minute=stats['per_minute'],both_active=stats['both_active_fraction'],sha256=sha,bc_approved=False)
    return row

def report(root,rows,target):
    import io
    seen=set()
    for row in rows:
        if row['sha256'] in seen:raise ValueError('duplicate recording '+row['episode'])
        seen.add(row['sha256'])
    count=sum(r['steps'] for r in rows if r['verified'])
    payload=dict(target=target,valid=count,episodes=rows)
    text=json.dumps(payload,ensure_ascii=False,indent=2)
    write(root/'progress.json',text)
    if rows:
        buf=io.StringIO();w=csv.DictWriter(buf,fieldnames=rows[0]);w.writeheader();w.writerows(rows);write(root/'episodes.csv',buf.getvalue())
    template=(Path(__file__).with_name('collection_report.html')).read_text(encoding='utf8')
    write(root/'report.html',template.replace('/*DATA*/',text.replace('<','\\u003c')))
    for milestone in range(100000,min(count,target)+1,100000):
        path=root/f'quality_{milestone}.json'
        if not path.exists():write(path,text)
    return count

def collect(root,target,seed,limit):
    from .trial import run
    root.mkdir(parents=True,exist_ok=True)
    with single_writer(root):
        checks=root/'checks';checks.mkdir(exist_ok=True)
        raw_root=root/'episodes';raw_root.mkdir(exist_ok=True)
        def refresh():
            files=[(PILOT/name,True) for name in BASELINE if (PILOT/name/'result.json').is_file()]
            files += [(p.parent,False) for p in sorted(raw_root.glob('*/result.json'))]
            rows=[]
            for folder,prior in files:
                path=checks/(folder.name+'.json')
                if not path.exists():write(path,json.dumps(inspect(folder,prior)))
                rows.append(read(path))
            return rows,report(root,rows,target)
        rows,count=refresh()
        while count<target and not (root/'PAUSE').exists():
            used={int(p.name.split('_')[1]) for p in raw_root.glob('multi_*')};next_seed=max(used|{seed-1})+1
            print('accepted',count,'target',target,'next seed',next_seed,flush=True)
            run(raw_root,'multi',next_seed,limit)
            rows,count=refresh()
            if len(rows)>=3 and all(not r['verified'] for r in rows[-3:]):raise RuntimeError('three successive unqualified recordings; inspect saved evidence')
        print('episode boundary stop',count,flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,default=DEFAULT);p.add_argument('--target',type=int,default=300000);p.add_argument('--first-seed',type=int,default=1000);p.add_argument('--limit',type=int,default=24000)
    a=p.parse_args();collect(a.root,a.target,a.first_seed,a.limit)
