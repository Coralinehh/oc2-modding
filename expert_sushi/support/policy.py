import itertools,math,random
from collections import Counter
from expert_sushi.support.navigation import Grid,V
from expert_sushi.support.evidence import ref,held,xy,sector
from .events import RAW,COOKED,FISH,CUT,SEA,RECIPE
MODES=('service','rice','chop','assembly','fire','coop','perturb','competition','pot','wrong','throw')
EXTRA=('handoff','drop','merge','incompatible','pot_plate','timeout','interrupt')
ORDERS=list(itertools.permutations((COOKED,FISH,SEA)))

class Policy:
    def __init__(self,seed,mode,variant,counts):
        self.r=random.Random(seed);self.mode=mode;self.order=ORDERS[variant%6];self.lead=variant%2
        self.counts=counts;self.cache={};self.age=Counter();self.prev=[[0]*4 for _ in range(2)]
        self.plate=None;self.k=0;self.delivered=0;self.last=None;self.stalled=[0,0]
        self.variant=variant;self.legacy=None;self.intent=[None,None];self.stir=False;self.taken=False;self.resume_at=0

    def select(self,opts,c,op):
        if not opts:return None
        old=self.cache.get((op,c));d={ref(x):x for x in opts}
        if old in d:return d[old]
        def cost(x):
            return self.counts[op,c,ref(x)]*.7+math.dist(xy(self.s['chefs'][c]['pos']),xy(x.get('center') or x['pos']))*.2+self.r.random()*1.5
        obj=min(opts,key=cost);self.cache[op,c]=ref(obj);return obj

    def go(self,c,t,op,key=1):
        if not t:return [0]*4
        s=self.s;ch=s['chefs'][c];p=xy(ch['pos']);dest=xy(t.get('center') or t['pos'])
        ids={ref(t),ref(t.get('onStation')),ref(t.get('item'))}-{None}
        field='kTarget' if key==2 else 'jTarget';native=ref(ch[field])
        self.intent[c]=(op,ref(t),native)
        if native in ids:
            if key==2:return [0,0,1,0]
            if key==0:return [0]*4
            return [0,int(not self.prev[c][1]),0,0]
        grid=self.grid;start=grid.cell(p);goal=grid.cell(dest)
        nearby=[(goal[0]+dx,goal[1]+dz) for dx,dz in V[1:]]
        if goal in grid.floor:nearby.append(goal)
        candidates=[]
        for cell in nearby:
            if cell not in grid.floor:continue
            path=grid.route(start,cell)
            if path is not None:
                bearing=sector(cell[0]-goal[0],cell[1]-goal[1])
                candidates.append((len(path)+min(1.5,.2*self.counts[op,c,ref(t),bearing]),cell,path))
        if not candidates:return [0]*4
        _,cell,path=min(candidates)
        waypoint=grid.center(path[0] if path else cell)
        if not path and math.dist(p,waypoint)<.58:waypoint=dest
        d=sector(waypoint[0]-p[0],waypoint[1]-p[1])
        if self.stalled[c]>=4:
            d=self.r.randrange(1,9);self.stalled[c]=0
        return [d,0,0,int(bool(path) and len(path)>3 and self.r.random()<.06)]
