"""Single independent episode. Keep truncated runs for diagnosis."""
import argparse
import gzip
import json
import time
from collections import Counter
from pathlib import Path
from oc2rl.env import OC2Env
from oc2rl.recording import RecordEpisodes
from expert_sushi.support.events import scan
from expert_sushi.support.evidence import held
from expert_sushi.verify import verify
from expert_sushi.scheduler import Expert


def run(root,mode,seed,limit):
    dest=root/f'{mode}_{seed}_{time.time_ns()}'
    dest.mkdir(parents=True)
    from .controller import ThrowExpert
    pol=Expert('multi',seed) if mode=='C' else ThrowExpert(seed,mode=='calibrate')
    event_file=(dest/'throws.jsonl').open('x',encoding='utf8')
    base=OC2Env(levels=(2,),n_chefs=2,frames_per_step=6)
    env=RecordEpisodes(base,dest/'raw',meta={'policy':mode,'seed':seed,'bc_approved':False})
    counts=Counter()
    times=[Counter(),Counter()]
    service=[]
    sim=0
    started=time.monotonic()
    try:
        obs,_=env.reset(options={'level':2})
        s=base.last_snapshot
        assert s['level']['levelConfig']=='Sushi_1_2_2P' and s['level']['gameMode']=='Survival'
        rec=env.writer.dir
        with gzip.open(dest/'schedule.jsonl.gz','xt',encoding='utf8') as f:
            for step in range(1,limit+1):
                prev=[x[:] for x in pol.prev]
                act=pol.act(s)
                obs,reward,term,trunc,info=env.step(act)
                n=base.last_snapshot
                if n['frame']-s['frame']!=6 or n['errors'] or not base.observation_space.contains(obs):
                    raise ValueError('invalid six-frame boundary')
                dt=n['unityTime']-s['unityTime']
                sim+=dt
                for event in getattr(pol,'events',[]):
                    event_file.write(json.dumps(event)+'\n')
                if getattr(pol,'events',[]):
                    event_file.flush()
                    pol.events.clear()
                ev=scan(s,n,act,prev)
                counts.update(e[0] for e in ev)
                delivered=n['score']['deliveries']-s['score']['deliveries']
                if delivered: service.append([sim,delivered,n['score']['total'],step])
                for c, (d,j,k,l) in enumerate(act):
                    name=pol.tasks[c][0]
                    cat='navigate' if d else 'process' if k else 'interact' if j else 'release' if prev[c][1] and name!='idle' else 'wait'
                    times[c][cat]+=dt
                    if cat=='wait' and held(s,c).get('isPlate'):times[c]['waiting_holding_plate']+=dt
                f.write(json.dumps([step,s['frame'],n['frame'],pol.tasks,pol.intent,prev,act,ev,n['score']],separators=(',',':'))+'\n')
                s=n
                if step%150==0:print(step,s['score'],pol.tasks,flush=True)
                if term or trunc:break
        env.close()
        if verify(rec)!=step+1:raise ValueError('trajectory length')
        report=dict(mode=mode,seed=seed,steps=step,natural=bool(term),truncated=bool(trunc or not term),sim_seconds=sim,wall_seconds=time.monotonic()-started,score=s['score'],events=counts,chef_seconds=times,deliveries=service,raw=str(rec),bc_approved=False)
        (dest/'result.json').write_text(json.dumps(report,indent=2),encoding='utf8')
        print(dest,report,flush=True)
    finally:
        event_file.close()
        env.close()


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('mode',choices=['C','D','calibrate'])
    p.add_argument('seed',type=int)
    p.add_argument('--limit',type=int,default=6500)
    args=p.parse_args()
    run(Path(__file__).resolve().parent.parent/'data'/'expert_throw_pilot',args.mode,args.seed,args.limit)
