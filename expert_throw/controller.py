from collections import Counter
from math import dist,hypot
from expert_sushi.support.evidence import ref,xy,held,sector
from expert_sushi.support.navigation import V
from expert_sushi.support.events import RAW,FISH,SEA,CUT,RECIPE
from expert_sushi.scheduler import Expert

FOODS=(RAW,FISH,SEA,CUT)
def objects(s):
    return {ref(x):x for x in s['items']+s['stations']['list']}
def point(x):
    return xy(x.get('center') or x['pos'])
def legal(h,t):
    food=h.get('object')
    if food not in FOODS or h.get('isPlate') or h.get('cooking') or not t:return False
    if food==RAW:return bool(t.get('cooking')) and not t['contents'] and bool(t.get('onStation'))
    if food==FISH:return t.get('kind')=='ChoppingBoard' and not t.get('item')
    code=FISH if food==CUT else SEA
    return bool(t.get('isPlate') and t.get('onStation') and code not in t['contents'] and not (Counter(t['contents'])-RECIPE))
def lane(grid,p,q,other):
    dx,dz=q[0]-p[0],q[1]-p[1]
    d=hypot(dx,dz)
    facing=sector(dx,dz)
    if not facing or not 1.5<=d<=4.9:return None
    vx,vz=V[facing]
    if abs(dx*vz-dz*vx)/hypot(vx,vz)>.24:return None
    for i in range(1,20):
        u=i/20
        m=(p[0]+dx*u,p[1]+dz*u)
        if grid.cell(m)!=grid.cell(q) and grid.cell(m) not in grid.floor:return None
        if dist(m,other)<.8:return None
    return facing,d

class ThrowExpert(Expert):
    def __init__(self,seed,calibration,profiles=None):
        super().__init__('multi',seed)
        self.calibration=calibration
        self.profiles=profiles or {}
        self.job=None
        self.tried=set()
        self.recover={}
        self.events=[]
    def emit(self,event,**kwargs):
        self.events.append(dict(event=event,frame=self.s['frame'],**kwargs))
    def finish(self,outcome,item=None):
        j=self.job
        self.emit('outcome',outcome=outcome,**j)
        if outcome=='floor' and item:self.recover[j['c']]=(ref(item),self.k+50)
        self.job=None
    def observe(self,s):
        j=self.job
        if not j:return
        world=objects(s); c=j['c']; i=world.get(j['iid']);t=world.get(j['tid'])
        if 'released' not in j:return
        if i and i.get('heldBy')==1-c:self.finish('other_chef');return
        if i and i.get('onStation'):
            self.finish('hit' if j['food']==FISH and ref(i['onStation'])==j['tid'] else 'wrong_station');return
        if i and i.get('heldBy') is None:
            j['last_pos']=i['pos']
            if not i['attached'] and hypot(*xy(i['velocity']))>.2:
                if 'flight' not in j:j['flight']=s['frame'];j['initial_velocity']=i['velocity']
            elif not i['attached'] and abs(i['velocity'][1])<.15 and self.k-j['released']>=4:
                self.finish('floor',i);return
        if t and not i and 'flight' in j:
            expected=Counter(j['before']); expected[FISH if j['food']==CUT else j['food']]+=1
            if Counter(t.get('contents',[]))==expected and not j.get('ambiguous'):
                self.finish('hit');return
        if self.k-j['released']>=12:self.finish('not_launched' if i and i.get('heldBy')==c else 'unknown')
    def act(self,s):
        prior=[a[:] for a in self.prev]
        self.s=s;self.observe(s)
        a=super().act(s);world=objects(s)
        for c,(iid,end) in list(self.recover.items()):
            t=world.get(iid)
            if self.k>end or not t or t['attached'] or held(s,c):
                self.emit('recovery_end',iid=iid,c=c,confirmed=ref(held(s,c))==iid);del self.recover[c];continue
            self.tasks[c]=('recover_floor',iid);self.prev=prior;a[c]=self.go(c,t,'recover_floor')
        if self.job is None:
            for c,(op,tid) in enumerate(self.tasks):
                h=held(s,c);t=world.get(tid)
                if op not in ('board','insert','assemble') or not legal(h,t) or ref(h) in self.tried:continue
                ch=s['chefs'][c]
                if ch['kAction']!='throw' or prior[c][2]:continue
                g=lane(self.grid,point(ch),point(t),point(s['chefs'][1-c]))
                if not g:continue
                face,d=g; band=int(d*2)
                profile=self.profiles.get((h['object'],face,band))
                if not self.calibration and (not profile or profile['success']<.9 or profile['n']<50 or profile['gain']<=0):continue
                self.job=dict(iid=ref(h),tid=tid,c=c,food=h['object'],start=self.k,face=face,distance=d,launch_pos=ch['pos'],before=t.get('contents',[]),op=op)
                self.tried.add(ref(h));break
        j=self.job
        if j and 'released' not in j:
            c=j['c'];ch=s['chefs'][c];h=held(s,c);t=world.get(j['tid'])
            g=lane(self.grid,point(ch),point(t),point(s['chefs'][1-c])) if t else None
            if ref(h)!=j['iid'] or not legal(h,t) or not g or self.k-j['start']>9:
                # Releasing held K can still launch: keep the evidence window.
                if prior[c][2]:j['released']=self.k;j['ambiguous']=True;a[c]=[0]*4
                else:self.finish('aborted')
            elif ch['aimingThrow'] and prior[c][2] and sector(*ch['facing'])==g[0]:
                a[c]=[0]*4;j['released']=self.k;j['release_frame']=s['frame'];j['release_pos']=ch['pos'];j['release_facing']=ch['facing'];self.emit('release',**j)
            elif sector(*ch['facing'])!=g[0]:a[c]=[g[0],0,int(prior[c][2]),0]
            elif ch['kAction']=='throw' or ch['aimingThrow']:a[c]=[0,0,1,0]
            else:self.finish('aborted')
        if self.job:
            j=self.job;c=j['c'];self.tasks[c]=('throw_'+j['op'],j['tid'])
            if 'released' in j:
                if a[1-c][1] and ref(s['chefs'][1-c]['jTarget']) in {j['tid'],ref(world.get(j['tid'],{}).get('onStation'))}:j['ambiguous']=True
                if held(s,c) and ref(held(s,c))==j['iid']:a[c]=[0]*4
        self.prev=[x[:] for x in a]
        return a
