import math
import heapq
from math import atan2, degrees, hypot

V = [(0, 0), (0, 1), (1, 1), (1, 0), (1, -1), (0, -1), (-1, -1), (-1, 0), (-1, 1)]


def xy(v):
    return v[0], v[2]


def ref(obj):
    return (obj or {}).get("entityId")


def held(s, chef):
    matches = [i for i in s["items"] if i.get("heldBy") == chef]
    if len(matches) > 1:
        raise ValueError("duplicate hand owner")
    return matches[0] if matches else {}


def sector(x, z):
    return (
        int((degrees(atan2(x, z)) + 22.5) % 360 // 45) + 1 if hypot(x, z) > 0.01 else 0
    )


def objects(s):
    return {ref(x): x for x in s["items"] + s["stations"]["list"]}


def point(x):
    return xy(x.get("center") or x["pos"])


class Grid:
    def __init__(self, s):
        g = s["grids"][0]
        if g["rotationY"] != 0 or len(s["grids"]) != 1:
            raise ValueError("unsupported grid")
        self.origin = xy(g["cell0Pos"])
        self.size = xy(g["cellSize"])
        self.block = set()
        for st in s["stations"]["list"]:
            a, b = st["cellMin"]
            c, d = st["cellMax"]
            self.block.update((x, z) for x in range(a, c + 1) for z in range(b, d + 1))
        xs, zs = zip(*self.block)
        self.floor = {
            (x, z)
            for x in range(min(xs), max(xs) + 1)
            for z in range(min(zs) + 1, max(zs))
        } - self.block

    def cell(self, p):
        return tuple(round((v - o) / w) for v, o, w in zip(p, self.origin, self.size))

    def center(self, c):
        return tuple(o + i * w for i, o, w in zip(c, self.origin, self.size))

    def route(self, start, goal):
        q = [(0, start, [])]
        seen = set()
        while q:
            cost, c, path = heapq.heappop(q)
            if c in seen:
                continue
            seen.add(c)
            if c == goal:
                return path
            for dx, dz in V[1:]:
                n = (c[0] + dx, c[1] + dz)
                if n not in self.floor or n in seen:
                    continue
                if (
                    dx
                    and dz
                    and (
                        (c[0] + dx, c[1]) not in self.floor
                        or (c[0], c[1] + dz) not in self.floor
                    )
                ):
                    continue
                heapq.heappush(q, (cost + math.hypot(dx, dz), n, path + [n]))
        return None


class Navigation:
    def go(self, c, t, op, key=1):
        if not t:
            return [0] * 4
        s = self.s
        ch = s["chefs"][c]
        p = xy(ch["pos"])
        dest = xy(t.get("center") or t["pos"])
        ids = {ref(t), ref(t.get("onStation")), ref(t.get("item"))} - {None}
        field = "kTarget" if key == 2 else "jTarget"
        native = ref(ch[field])
        self.intent[c] = (op, ref(t), native)
        if native in ids:
            if key == 2:
                return [0, 0, 1, 0]
            if key == 0:
                return [0] * 4
            return [0, int(not self.prev[c][1]), 0, 0]
        grid = self.grid
        start = grid.cell(p)
        goal = grid.cell(dest)
        nearby = [(goal[0] + dx, goal[1] + dz) for dx, dz in V[1:]]
        if goal in grid.floor:
            nearby.append(goal)
        candidates = []
        for cell in nearby:
            if cell not in grid.floor:
                continue
            path = grid.route(start, cell)
            if path is not None:
                candidates.append((len(path), cell, path))
        if not candidates:
            return [0] * 4
        _, cell, path = min(candidates)
        waypoint = grid.center(path[0] if path else cell)
        if not path and math.dist(p, waypoint) < 0.58:
            waypoint = dest
        d = sector(waypoint[0] - p[0], waypoint[1] - p[1])
        if self.stalled[c] >= 4:
            d = self.r.randrange(1, 9)
            self.stalled[c] = 0
        return [d, 0, 0, int(bool(path) and len(path) > 3 and self.r.random() < 0.06)]
