import heapq
import math
from .evidence import xy
V = [(0,0),(0,1),(1,1),(1,0),(1,-1),(0,-1),(-1,-1),(-1,0),(-1,1)]

class Grid:
    def __init__(self,s):
        g=s['grids'][0]
        if g['rotationY'] != 0 or len(s['grids'])!=1:
            raise ValueError('unsupported grid')
        self.origin=xy(g['cell0Pos']); self.size=xy(g['cellSize'])
        self.block=set()
        for st in s['stations']['list']:
            a,b=st['cellMin'];c,d=st['cellMax']
            self.block.update((x,z) for x in range(a,c+1) for z in range(b,d+1))
        xs,zs=zip(*self.block)
        self.floor={(x,z) for x in range(min(xs),max(xs)+1) for z in range(min(zs)+1,max(zs))}-self.block

    def cell(self,p):
        return tuple(round((v-o)/w) for v,o,w in zip(p,self.origin,self.size))

    def center(self,c):
        return tuple(o+i*w for i,o,w in zip(c,self.origin,self.size))

    def route(self,start,goal):
        q=[(0,start,[])]; seen=set()
        while q:
            cost,c,path=heapq.heappop(q)
            if c in seen:continue
            seen.add(c)
            if c==goal:return path
            for dx,dz in V[1:]:
                n=(c[0]+dx,c[1]+dz)
                if n not in self.floor or n in seen:continue
                if dx and dz and ((c[0]+dx,c[1]) not in self.floor or (c[0],c[1]+dz) not in self.floor):continue
                heapq.heappush(q,(cost+math.hypot(dx,dz),n,path+[n]))
        return None
