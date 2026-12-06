"""Read existing throw acceptance recordings; never consume locked test groups."""
import gzip,json
from math import hypot,dist
from collections import Counter
from pathlib import Path
from expert_sushi.support.evidence import xy,held,ref
from .controller import FOODS
root=Path(__file__).resolve().parents[1]/'data'
out=root/'expert_throw_pilot'/'history';out.mkdir(exist_ok=True)
records=[]
for raw in (root/'coverage12').glob('accept*/throw*/attempt_*/raw/*/steps.jsonl.gz'):
    jobs={}
    with gzip.open(raw,'rt') as file:
        prev=json.loads(next(file));previous=[[0]*4,[0]*4]
        for line in file:
            row=json.loads(line);s=prev['snapshot'];n=row['snapshot'];a=prev['actions']
            for c in (0,1):
                h=held(s,c)
                if h.get('object') in FOODS and s['chefs'][c]['aimingThrow'] and previous[c][2] and not a[c][2]:
                    jobs[ref(h)]=dict(c=c,food=h['object'],iid=ref(h),release=s['frame'],origin=s['chefs'][c]['pos'],source=str(raw),flight=False)
            by={ref(x):x for x in n['items']}
            for iid,j in list(jobs.items()):
                i=by.get(iid);peer=1-j['c'];elapsed=n['frame']-j['release']
                if i and not i['attached'] and hypot(*xy(i['velocity']))>.2:
                    if not j['flight']:j['v_first']=i['velocity']
                    j['flight']=True
                receiver=n['chefs'][peer]
                if i and i.get('heldBy')==peer:
                    j.update(result='peer_received',j_at_capture=a[peer][1],receiver_facing=receiver['facing'],at=n['frame'])
                elif elapsed>=72:j.update(result='unresolved',at=n['frame'])
                if 'result' in j:records.append(j);del jobs[iid]
            prev=row;previous=a
(out/'events.json').write_text(json.dumps(records,indent=2))
print(Counter((j['food'],j['result']) for j in records))
