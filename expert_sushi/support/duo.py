from math import dist
from expert_sushi.support.evidence import ref,held,xy,sector
from .events import SEA
def stage(policy,s,c,cell):
    grid=policy.grid;p=xy(s['chefs'][c]['pos']);goal=grid.center(cell)
    route=grid.route(grid.cell(p),cell)
    if route is None:return [0]*4
    wp=grid.center(route[0]) if route else goal
    return [sector(wp[0]-p[0],wp[1]-p[1]),0,0,0] if dist(p,goal)>.36 else [0]*4
