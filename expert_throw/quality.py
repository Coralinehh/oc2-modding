"""Per-chef labels kept outside the immutable six-frame trajectories."""
import gzip,json
from collections import Counter
from pathlib import Path
from math import dist
from expert_sushi.support.evidence import held,ref,xy
from expert_sushi.attempts import result_for

def label(src,output):
    report=json.loads((src/'result.json').read_text()); dest=output/src.name
    dest.mkdir(parents=True,exist_ok=False)
    counts=[Counter(),Counter()]; previous_fail={}; raw=Path(report['raw'])/'steps.jsonl.gz'
    with gzip.open(raw,'rt') as f,gzip.open(src/'schedule.jsonl.gz','rt') as trace,gzip.open(dest/'labels.jsonl.gz','xt',encoding='utf8') as labels:
        current=json.loads(next(f));prev=[[0]*4,[0]*4]
        for line,log in zip(f,trace,strict=True):
            after=json.loads(line);s=current['snapshot'];n=after['snapshot']
            k,f0,f1,tasks,_,p,act,events,_=json.loads(log)
            if prev!=p or current['actions']!=act or (f0,f1)!=(s['frame'],n['frame']):raise ValueError('misaligned')
            pair=[]
            objects={ref(x):x for x in s['items']+s['stations']['list']}
            for c,(op,tid) in enumerate(tasks):
                d,j,key,l=act[c];old=held(s,c);new=held(n,c);delta=dist(xy(s['chefs'][c]['pos']),xy(n['chefs'][c]['pos']))
                tag='unclassified';weight=0.; recovered=False
                if j and not p[c][1]:
                    ok=result_for(op,c,tid,s,n,events); token=(op,tid)
                    if ok:
                        tag='effective_interaction';weight=1.
                        recovered=previous_fail.pop((c,token),None) is not None
                    else:
                        recent=previous_fail.get((c,token))
                        tag='repeat_unconfirmed' if recent and k-recent<=3 else 'unconfirmed_interaction'
                        previous_fail[c,token]=k
                elif key and op=='chop' and any(e[0] in ('chop_progress','board_fish_replaced_chopped') and e[1]==tid for e in events):
                    tag='effective_processing';weight=1.
                elif key and op=='chop' and n['chefs'][c]['operating']:
                    tag='continued_processing';weight=.8
                elif d and delta>.035 and tid in objects:
                    t=objects[tid];target=xy(t.get('center') or t['pos'])
                    closer=dist(xy(n['chefs'][c]['pos']),target)<dist(xy(s['chefs'][c]['pos']),target)
                    tag='target_approach' if closer else 'other_navigation';weight=.7 if closer else 0.
                elif d:tag='turn_or_blocked'
                elif p[c][1] and op!='idle':tag='release_edge';weight=.5
                elif op=='idle':tag='unassigned_wait'
                else:tag='unclassified_wait'
                counts[c][tag]+=1
                pair.append(dict(label=tag,bc_weight_suggestion=weight,recovery=recovered))
            labels.write(json.dumps([k,f0,f1,pair],separators=(',',':'))+'\n');prev=act;current=after
    (dest/'summary.json').write_text(json.dumps(dict(recording=str(raw),per_chef=counts,training_eligible=False),indent=2))
    return counts

if __name__=='__main__':
    root=Path(__file__).resolve().parents[1]/'data'
    for p in (root/'expert_sushi_pilot').glob('multi*/result.json'):
        if json.loads(p.read_text())['natural']:print(p.parent.name,label(p.parent,root/'expert_throw_pilot'/'quality'))
