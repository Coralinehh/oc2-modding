"""Story 1-2 sushi. Native target IDs are execution evidence, not policy inputs for BC."""
from collections import Counter
from itertools import product
from math import dist
from expert_sushi.support.policy import Policy
from expert_sushi.support.events import RAW, COOKED, FISH, CUT, SEA, RECIPE
from expert_sushi.support.navigation import Grid
from expert_sushi.support.evidence import ref, held, xy

class Expert(Policy):
    def __init__(self, mode, seed):
        super().__init__(seed, mode, seed % 6, Counter())
        self.rice_chef = seed % 2
        self.tasks = [None, None]
        self.blocked = Counter()
        self.until = {}

    def act(self, s):
        self.s = s
        self.grid = Grid(s)
        self.k += 1
        self.intent = [None, None]
        chefs = s['chefs']
        pos = [xy(ch['pos']) for ch in chefs]
        for c in range(2):
            self.stalled[c] = self.stalled[c]+1 if self.last and self.prev[c][0] and dist(pos[c],self.last[c])<.035 else 0
        self.last = pos
        st = s['stations']['list']
        items = s['items']
        byid = {ref(x): x for x in items}
        boards = [x for x in st if x['kind']=='ChoppingBoard']
        pots = [x for x in items if x.get('cooking') and x.get('onStation')]
        dishes = [x for x in items if x.get('isPlate') and not (Counter(x['contents'])-RECIPE)]
        reachable_dishes=[p for p in dishes if p.get('onStation') or p.get('heldBy') is not None]
        # Reserve physical plates across steps. Returned stack members are not loose plates.
        lanes=getattr(self,'lanes',[])
        eligible={ref(p):p for p in reachable_dishes}
        lanes=[i for i in lanes if i in eligible]
        ordered=sorted(reachable_dishes,key=lambda p:(-len(p['contents']),ref(p)))
        for p in ordered:
            if ref(p) not in lanes:lanes.append(ref(p))
        self.lanes=lanes[:2 if self.mode=='multi' else 1]
        orders = s['orders']['active']
        if any(Counter(o['contents'])!=RECIPE for o in orders):
            raise ValueError('unrecognized Story 1-2 recipe')
        capacity = min(len(orders),2 if self.mode=='multi' else 1)
        prepared = {food: sum(food in x['contents'] for x in dishes) for food in RECIPE}
        prepared[COOKED] += sum(bool(x['contents']) for x in pots)
        prepared[FISH] += sum(x['object'] in (FISH,CUT) for x in items)
        prepared[SEA] += sum(x['object']==SEA for x in items)
        ready = [x for x in pots if x['contents']==[RAW] and x['cooking']['state'] in ('Completed','OverDoing')]
        empty = [x for x in st if x['kind']=='Counter' and not x['item']]
        choices = []
        for c in range(2):
            opts = [(0,'idle',None,0, frozenset())]
            h = held(s,c)
            def offer(op, targets, value, role, key=1, extra=()):
                if self.mode=='fixed' and role is not None and ((c==self.rice_chef)!=role):
                    return
                for t in targets:
                    token=(op,ref(t))
                    if self.until.get((c,token),0)>self.k:continue
                    d=dist(pos[c],xy(t.get('center') or t['pos']))
                    rank=value-d*1.25+ (5 if token==self.tasks[c] else 0)
                    locks={('entity',ref(t)),*extra}
                    support=ref(t.get('onStation'))
                    if support is not None:locks.add(('entity',support))
                    opts.append((rank,op,t,key,frozenset(locks)))
            available=[p for p in dishes if p.get('onStation') and p.get('heldBy') is None]
            def plates_for(food):
                return [p for p in available if ref(p) in self.lanes and food not in p['contents'] and len(p['contents'])<3]
            def partners(p):
                have=Counter(p['contents'])
                return [q for q in available if ref(q)!=ref(p) and q['contents'] and have and not ((have+Counter(q['contents']))-RECIPE)]
            if h.get('isPlate'):
                content=h['contents']
                if Counter(content)==RECIPE and orders:
                    offer('deliver',[x for x in st if x['kind']=='ServingWindow'],160,None)
                else:
                    for q in partners(h):
                        offer('merge_plates',[q],143+len(q['contents']),None)
                    if COOKED not in content:offer('plate_rice',ready,132,None)
                    if FISH not in content:offer('plate_fish',[x for x in items if x['object']==CUT and x.get('onStation')],111,None)
                    if SEA not in content:offer('plate_sea',[x for x in items if x['object']==SEA and x.get('onStation')],108,None)
                    offer('park_plate',empty,50,None)
            elif h.get('object')==RAW:
                offer('insert',[p for p in pots if not p['contents']],100,None)
            elif h.get('object')==FISH:
                offer('board',[b for b in boards if not b['item']],100,None)
            elif h.get('object') in (CUT,SEA):
                food=FISH if h['object']==CUT else SEA
                for p in plates_for(food):offer('assemble',[p],101+24*len(p['contents']),None)
                if not plates_for(food):offer('stage_food',empty,60,None)
            elif not h:
                for p in available:
                    contents=p['contents']
                    if Counter(contents)==RECIPE and orders:offer('take_meal',[p],155,None)
                    elif partners(p):
                        if all(ref(p)<ref(q) for q in partners(p)):
                            offer('take_merge_plate',[p],132,None,extra=[('service','merge')])
                    elif ready and ref(p) in self.lanes and COOKED not in contents:offer('get_rice_plate',[p],118+len(contents)*4,True,extra=[('service','rice')])
                for food,kind in ((SEA,SEA),(FISH,CUT)):
                    staged=[i for i in items if i['object']==kind and i.get('onStation') and i.get('heldBy') is None]
                    if plates_for(food):
                        offer('recover_staged',staged,103,False if food==FISH else None)
                for b in boards:
                    x=byid.get(ref(b['item']),{})
                    if x.get('object')==FISH:offer('chop',[b],102,False,key=2)
                    if x.get('object')==CUT and plates_for(FISH):offer('take_cut',[b],106,False)
                for food,name,priority,role in [(COOKED,'rice',97,True),(FISH,'fish',95,False),(SEA,'seaweed',86,None)]:
                    if prepared[food]<capacity:
                        raw=RAW if food==COOKED else food
                        offer('fetch_'+name,[x for x in st if x.get('dispenses')==raw],priority,role,extra=[('supply',food)])
                if (not available or len(self.lanes)<capacity) and not any(p.get('heldBy') is not None for p in dishes):
                    offer('take_stack',[x for x in items if x.get('stackSize',0)>0],115,None)
            else:offer('free_hand',empty,45,None)
            choices.append(opts)
        pair=max((ab for ab in product(*choices) if not ab[0][4]&ab[1][4]),key=lambda ab:ab[0][0]+ab[1][0])
        result=[]
        for c,(_,op,t,key,_) in enumerate(pair):
            token=(op,ref(t))
            self.tasks[c]=token
            action=self.go(c,t,op,key) if t else [0]*4
            if t and not self.intent[c]:self.intent[c]=(op,ref(t),None)
            result.append(action)
        self.prev=[a[:] for a in result]
        return result
