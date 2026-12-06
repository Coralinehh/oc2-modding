"""One physical trial per reset, with native ID evidence at six-frame boundaries."""
import gzip,json,math,time
from pathlib import Path
from collections import Counter
from expert_sushi.support.events import FISH,SEA,CUT,RAW
from expert_sushi.support.duo import stage
from expert_sushi.support.policy import Policy
from expert_sushi.support.navigation import Grid,V
from expert_sushi.support.evidence import xy,ref,held,sector
from oc2rl.env import OC2Env
from oc2rl.recording import RecordEpisodes
from .controller import legal,objects,point,FOODS
from expert_sushi.verify import verify

ROOT=Path(__file__).resolve().parents[1]/'data'/'expert_throw_pilot'/'probe_b'
def run(kind,k):
    food,route=kind.split('-')
    dest=ROOT/kind/f'{k:03d}'; dest.mkdir(parents=True,exist_ok=False)
    c=k%2;other=1-c
    p=Policy(k,'service',0,Counter());base=OC2Env(levels=(2,),frames_per_step=6,retry_interval=None)
    env=RecordEpisodes(base,dest/'raw',meta={'policy':'throw_probe','task':kind,'seed':k,'bc_approved':False})
    out=dict(kind=kind,k=k,c=c,outcome='setup_timeout',released=False); release=None;target=None; iid=None;flight=False;age=0;staged=False;was_air=False
    try:
        env.reset(options={'level':2});s=base.last_snapshot;rec=env.writer.dir
        if s['level']['levelConfig']!='Sushi_1_2_2P' or s['level']['gameMode']!='Survival':raise ValueError('wrong session')
        for step in range(120):
            p.s=s;p.grid=grid=Grid(s);w=objects(s);st=s['stations']['list'];h=held(s,c);peer=held(s,other)
            ch=s['chefs'][c]; otherch=s['chefs'][other];a=[[0]*4 for _ in range(2)]
            boards=[x for x in st if x['kind']=='ChoppingBoard']
            if release is None:
                if not h and iid is None:
                    ready=[b for b in boards if w.get(ref(b['item']),{}).get('object')==CUT]
                    boardfish=[b for b in boards if w.get(ref(b['item']),{}).get('object')==FISH]
                    if food==CUT and ready:a[c]=p.go(c,ready[0],'get_cut')
                    elif food==CUT and boardfish:a[c]=p.go(c,boardfish[0],'chop',2)
                    else:a[c]=p.go(c,next(x for x in st if x.get('dispenses')==(FISH if food==CUT else food)),'fetch')
                elif h.get('object')==FISH and food==CUT:
                    a[c]=p.go(c,next(b for b in boards if not b['item']),'board')
                elif h.get('object')==food and food in FOODS:
                    iid=ref(h)
                    if route=='catch':
                        endcell=(2,-2);cell=(-1-(k//2)%2,-2);face=3
                        a[other]=stage(p,s,other,endcell)
                        q=point(otherch)
                        allowed=not peer
                    else:
                        targets=sorted([x for x in w.values() if legal(h,x)],key=ref)
                        if not targets:out['outcome']='unavailable';break
                        t=targets[(k//2)%len(targets)] if target is None else w.get(target)
                        if not t or not legal(h,t):out['outcome']='target_changed';break
                        target=ref(t);q=point(t);ex,ez=grid.cell(q)
                        dz=1 if ez>0 else -1
                        dx=(0,0,1,-1)[(k//4)%4]
                        reach=2+(k//2)%2
                        cell=(ex-dx*reach,ez-dz*reach)
                        face=sector(dx,dz)
                        allowed=cell in grid.floor
                        if not allowed:out['outcome']='infeasible_geometry';break
                    if not allowed:out['outcome']='target_changed';break
                    a[c]=stage(p,s,c,cell)
                    if math.dist(point(ch),grid.center(cell))<.45 and (route!='catch' or math.dist(point(otherch),grid.center(endcell))<.45):staged=True
                    if staged:
                        a[c]=[0]*4;a[other]=[0]*4
                        if ch['aimingThrow']:a[c][2]=1
                        if not ch['aimingThrow'] and (not face or sum(x*y for x,y in zip(ch['facing'],V[face]))/math.hypot(*V[face])<.97):a[c]=[face,0,0,0]
                        elif ch['kAction']=='throw' or ch['aimingThrow']:
                            if route=='catch' and (k//2)%2==0 and sector(*otherch['facing'])!=7:a[other]=[7,0,0,0]
                            elif age<1+(k//2)%3 or not ch['aimingThrow']:a[c]=[0,0,1,0];age+=1
                            else:
                                a[c]=[0]*4;release=step;out.update(released=True,iid=iid,tid=target,release_frame=s['frame'],pos=ch['pos'],facing=ch['facing'],distance=math.dist(point(ch),q),target_pos=q,aim_steps=age,prev=p.prev,other_facing=otherch['facing'],contents_before=t.get('contents',[]) if route!='catch' else None)
                else:out['outcome']='unexpected_hand';break
            if release is not None and route=='catch':
                # Alternate no-button controls and rising J after release.
                a[other][1]=int((k//4)%2==1 and (step-release)%2==0)
            obs,_,term,trunc,_=env.step(a);n=base.last_snapshot
            if n['frame']-s['frame']!=6 or n['errors'] or not base.observation_space.contains(obs):raise ValueError('bad boundary')
            p.prev=[x[:] for x in a]
            if release is not None:
                i=objects(n).get(iid);destobj=objects(n).get(target)
                if i and i.get('heldBy')==other:
                    out['outcome']=('catch' if was_air or step==release else 'received_unverified') if route=='catch' else 'other_chef';out['receiver_action']=a[other];break
                if i and i.get('onStation'):
                    out['outcome']='hit' if route=='facility' and food==FISH and ref(i['onStation'])==target else 'wrong_station';break
                was_air=bool(i and not i['attached'] and i['pos'][1]>.6 and math.hypot(*xy(i['velocity']))>.2)
                if i and not i['attached']:
                    if math.hypot(*xy(i['velocity']))>.2:
                        if not flight:out['v0']=i['velocity']
                        flight=True
                    if step-release>=4 and math.hypot(*xy(i['velocity']))<.12 and abs(i['velocity'][1])<.15:
                        out['outcome']='floor';out['land']=i['pos'];break
                if route=='facility' and destobj and not i and flight:
                    expected=Counter(out['contents_before']);expected[FISH if food==CUT else food]+=1
                    if Counter(destobj.get('contents',[]))==expected:out['outcome']='hit';break
                if step-release>=12:out['outcome']='not_launched' if i and i.get('heldBy')==c else 'unknown';break
            if term or trunc:break
            s=n
        out.update(step=step,flight=flight,elapsed_after_release=None if release is None else (step-release+1)*.1,raw=str(rec))
    finally:env.close()
    verify(rec)
    (dest/'probe.json').write_text(json.dumps(out))
    return out

if __name__=='__main__':
    import argparse
    ap=argparse.ArgumentParser();ap.add_argument('--count',type=int,default=50);args=ap.parse_args()
    for k in range(args.count):
        for food in FOODS:
            for route in ('facility','catch'):
                kind=food+'-'+route
                if (ROOT/kind/f'{k:03d}'/'probe.json').exists():continue
                r=run(kind,k);print(kind,k,r['outcome'],flush=True)
