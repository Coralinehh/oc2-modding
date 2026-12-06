"""Evidence from adjacent raw boundaries; unavailable native counters stay null."""
import gzip
import json
from collections import Counter
from pathlib import Path
from expert_sushi.support.events import RAW, FISH, SEA, COOKED, CUT, RECIPE
from expert_sushi.support.evidence import held,ref


def inspect(folder):
    r=json.loads((folder/'result.json').read_text())
    counters=Counter()
    wait=[Counter(),Counter()]
    actions=[Counter(),Counter()]
    prior=None
    with gzip.open(Path(r['raw'])/'steps.jsonl.gz','rt') as source,gzip.open(folder/'schedule.jsonl.gz','rt') as trace:
        current=json.loads(next(source))
        for line,label in zip(source,trace,strict=True):
            after=json.loads(line)
            s=current['snapshot']
            n=after['snapshot']
            _,f0,f1,tasks,intents,prev,action,events,score=json.loads(label)
            assert current['actions']==action and (prior is None or prior==prev)
            prior=action
            dt=n['unityTime']-s['unityTime']
            items=s['items']
            targets={ref(x):x for x in s['stations']['list']}
            pots=[x for x in items if x.get('cooking') and targets.get(ref(x.get('onStation')),{}).get('kind')=='Hob']
            plates=[x for x in items if x.get('isPlate')]
            demand=len(s['orders']['active'])
            rice=sum(COOKED in p['contents'] for p in plates)+sum(bool(p['contents']) for p in pots)+sum(x['object']==RAW for x in items)
            options=bool(demand>rice and any(not p['contents'] for p in pots))
            for c,(op,tid) in enumerate(tasks):
                if op=='idle':
                    tag='empty_hand_and_spare_rice_capacity' if options and not held(s,c) else 'no_order' if not demand else 'other_unassigned'
                    wait[c][tag]+=dt
                d,j,k,l=action[c]
                if j and not prev[c][1]:
                    actions[c]['j_edges']+=1
                    if tasks[c][0]=='deliver':
                        diff=n['score']['deliveries']-s['score']['deliveries']
                        if diff==0:actions[c]['deliver_edge_without_confirmation']+=1
            for name,obj,c,data in events:
                if name=='cooking_state' and data[-1]=='Ruined':counters['burnt_batches']+=1
                if name=='bin_disposal':counters['confirmed_disposals']+=1
                if name=='same_target_attempt':counters['concurrent_j_same_native_target']+=1
            current=after
    times=[x[0] for x in r['deliveries']]
    return dict(idle_seconds_by_context=wait,j_edges_by_chef=actions,events=counters,
                native_wrong_delivery_count=None,first_delivery=times[0] if times else None,
                intervals=[round(b-a,3) for a,b in zip(times,times[1:])],wall_seconds=r['wall_seconds'])

if __name__=='__main__':
    root=Path(__file__).resolve().parents[1]/'data'/'expert_sushi_pilot'
    for f in root.glob('*/result.json'):
        d=inspect(f.parent)
        (f.parent/'diagnostics.json').write_text(json.dumps(d,indent=2))
