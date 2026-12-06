"""Reproduce per-game metrics by joining raw frames to the scheduler trace."""
import gzip
import json
import statistics
from collections import Counter
from pathlib import Path
from expert_sushi.support.evidence import held, ref, xy
from math import dist


def audit(folder):
    result=json.loads((folder/'result.json').read_text())
    raw=Path(result['raw'])/'steps.jsonl.gz'
    occupied=[Counter(),Counter()]
    dual=0.
    missing_plate_wait=[0.,0.]
    idle_with_order=[0.,0.]
    attempts=[Counter(),Counter()]
    with gzip.open(raw,'rt',encoding='utf8') as stream, gzip.open(folder/'schedule.jsonl.gz','rt',encoding='utf8') as trace:
        s=json.loads(next(stream))['snapshot']
        for boundary,log in zip(stream,trace,strict=True):
            n=json.loads(boundary)['snapshot']
            _,start,end,tasks,intents,prev,act,events,score=json.loads(log)
            assert (start,end)==(s['frame'],n['frame'])
            dt=n['unityTime']-s['unityTime']
            activity=[]
            for c in range(2):
                op,tar=tasks[c]
                d,j,k,l=act[c]
                moved=dist(xy(s['chefs'][c]['pos']),xy(n['chefs'][c]['pos']))>.035
                names={e[0] for e in events if e[2]==c}
                cut=op=='chop' and any(e[1]==tar and e[0] in ('chop_progress','board_fish_replaced_chopped') for e in events)
                confirmed=bool(names & {'acquired','place_station','rice_insert','rice_plate','bin_disposal','hand_to_hand'})
                confirmed |= bool(j and (score['deliveries']>s['score']['deliveries'] and op=='deliver' or held(s,c) and not held(n,c) and any(e[0].startswith('plate_add_') for e in events)))
                if confirmed:attempts[c][op]+=1
                if cut and any(e[0]=='board_fish_replaced_chopped' and e[1]==tar for e in events):attempts[c]['finish_chop']+=1
                cat='interaction' if confirmed else 'processing' if cut or k and n['chefs'][c]['operating'] else 'navigation' if d and moved else 'blocked_move' if d else 'button_edge' if j or k or prev[c][1] and op!='idle' else 'wait'
                occupied[c][cat]+=dt
                activity.append(cat in ('navigation','interaction','processing'))
                if cat=='wait' and held(s,c).get('isPlate') and any(i.get('contents') and i.get('cooking',{}).get('state')=='Progressing' for i in s['items']):missing_plate_wait[c]+=dt
                if op=='idle' and s['orders']['active']:idle_with_order[c]+=dt
            if all(activity):dual+=dt
            s=n
    durations=result['sim_seconds']
    times=[v[0] for v in result['deliveries']]
    return dict(strategy=result['mode'],seed=result['seed'],natural=result['natural'],score=result['score'],deliveries_sim_seconds=times,
        per_minute=result['score']['deliveries']*60/durations,mean_delivery_interval=statistics.mean(b-a for a,b in zip(times,times[1:])) if len(times)>1 else None,
        seconds_by_chef=occupied,observed_task_completions=attempts,both_active_fraction=dual/durations,
        wait_fraction=[x['wait']/durations for x in occupied],plate_wait_during_cooking_seconds=missing_plate_wait,
        unassigned_with_order_seconds=idle_with_order,events=result['events'],steps=result['steps'],sim_seconds=durations)

if __name__=='__main__':
    root=Path(__file__).resolve().parents[1]/'data'/'expert_sushi_pilot'
    for f in sorted(root.glob('*/result.json')):
        a=audit(f.parent)
        print(f.parent.name,a['score']['total'],len(a['deliveries_sim_seconds']),a['wait_fraction'],a['both_active_fraction'],flush=True)
        (f.parent/'efficiency.json').write_text(json.dumps(a,indent=2))
