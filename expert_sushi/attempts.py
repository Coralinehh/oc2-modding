"""Audit interaction attempts using native results. No-effect and ambiguous stay distinct."""
from collections import Counter
import gzip
import json
from pathlib import Path
from expert_sushi.support.evidence import held,ref


def result_for(op,c,tid,s,n,events):
    a,b=held(s,c),held(n,c)
    my={e[0] for e in events if e[2]==c}
    if op=='deliver':return n['score']['deliveries']>s['score']['deliveries']
    if op=='insert':return 'rice_insert' in my
    if op=='plate_rice':return 'rice_plate' in my
    if op=='board':return any(e[0]=='board_raw_fish' and e[1]==tid for e in events) and not b
    if op.startswith('fetch_') or op in ('take_stack','get_rice_plate','take_meal','take_cut','take_merge_plate','recover_staged'):
        return not a and bool(b)
    if op in ('stage_food','park_plate','free_hand'):return any(e[0]=='place_station' and e[1]==tid and e[2]==c for e in events)
    if op=='assemble':return any(e[0].startswith('plate_add_') and e[1]==tid for e in events) and not b
    if op in ('plate_fish','plate_sea'):return ref(a)==ref(b) and a.get('contents')!=b.get('contents')
    if op=='merge_plates':
        ids={tid,ref(a)}
        before={ref(i):tuple(i['contents']) for i in s['items'] if ref(i) in ids and i.get('isPlate')}
        after={ref(i):tuple(i['contents']) for i in n['items'] if ref(i) in ids and i.get('isPlate')}
        return any(len(after.get(k,()))>len(v) for k,v in before.items())
    return None


def inspect(folder):
    r=json.loads((folder/'result.json').read_text())
    counts=[Counter(),Counter()]
    pending=set()
    both=0
    with gzip.open(Path(r['raw'])/'steps.jsonl.gz','rt') as raw,gzip.open(folder/'schedule.jsonl.gz','rt') as trace:
        s=json.loads(next(raw))['snapshot']
        for a,b in zip(raw,trace,strict=True):
            n=json.loads(a)['snapshot']
            step,_,_,tasks,intents,prev,act,events,_=json.loads(b)
            if tasks[0][1] is not None and tasks[0][1]==tasks[1][1]:both+=1
            for c,(op,tid) in enumerate(tasks):
                if act[c][1] and not prev[c][1]:
                    success=result_for(op,c,tid,s,n,events)
                    key=(c,op,tid)
                    if success is None:counts[c]['unclassified']+=1
                    elif success:
                        counts[c]['native_expected_result']+=1
                        if key in pending:counts[c]['recovered_same_task_target']+=1;pending.remove(key)
                    else:
                        counts[c]['unconfirmed_expected_result']+=1
                        if key not in pending:counts[c]['distinct_failed_runs']+=1
                        pending.add(key)
            s=n
    return dict(by_chef=counts,concurrent_same_planned_target_steps=both,outstanding_at_end=len(pending))

if __name__=='__main__':
    root=Path(__file__).resolve().parents[1]/'data'/'expert_sushi_pilot'
    for f in root.glob('*/result.json'):
        (f.parent/'attempts.json').write_text(json.dumps(inspect(f.parent),indent=2))
