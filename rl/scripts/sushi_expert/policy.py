import random
from math import dist, hypot
from .navigation import objects, point, V, held, ref, sector
from .evidence import Release, eligible
from .board_traffic import behind_board_route
from .scheduler import PipelineExpert


class FastKitchen(PipelineExpert):
    def __init__(self, seed):
        self.r = random.Random(seed)
        self.k = 0
        self.tasks = [None, None]
        self.last = None
        self.stalled = [0, 0]
        self.prev = [[0] * 4 for _ in range(2)]
        self.active = self.recovery = None
        self.tried = set()
        self.events = []
        self.tie_preference = {}
        self.missed = set()
        self.reservations = [{"plan": (None, None, None), "until": 0} for _ in range(2)]

    def act(self, s):
        self.world = objects(s)
        prior = self.prev
        actions = super().act(s)
        self.transport(s, actions, prior)
        self.board_detour = None
        for cutter, (op, board_id) in enumerate(self.tasks):
            if op != "chop" or actions[cutter] != [0, 0, 1, 0]:
                continue
            other = 1 - cutter
            a = actions[other]
            # Preserve native interactions and throw aiming/press/release edges.
            target = self.world.get(self.tasks[other][1])
            if (
                not a[0]
                or any(a[1:3])
                or self.tasks[other][0].startswith("throw_")
                or not target
            ):
                continue
            chef = point(s["chefs"][other])
            worker = point(s["chefs"][cutter])
            board = point(self.world[board_id])
            direction = behind_board_route(
                self.grid, chef, worker, board, point(target), a[0]
            )
            if direction is not None:
                actions[other] = [direction, 0, 0, 0]
                self.board_detour = other, direction
            elif dist(chef, worker) <= 3 * min(self.grid.size):
                actions[other][3] = 0
        self.prev = [a[:] for a in actions]
        return actions

    def shot(self, c, target):
        ch = self.s["chefs"][c]
        p = point(ch)
        q = point(target)
        peer = point(self.s["chefs"][1 - c])
        dx, dz = q[0] - p[0], q[1] - p[1]
        face = sector(dx, dz)
        if not face:
            return None
        vx, vz = V[face]
        length = hypot(vx, vz)
        vx /= length
        vz /= length
        reach = dx * vx + dz * vz
        miss = abs(dx * vz - dz * vx)
        if not 1.45 <= reach <= 7 or miss > 0.62:
            return None
        for k in range(1, 25):
            u = reach * k / 24
            v = (p[0] + u * vx, p[1] + u * vz)
            if dist(v, peer) < 0.68:
                return None
            if (
                self.grid.cell(v) != self.grid.cell(q)
                and self.grid.cell(v) not in self.grid.floor
            ):
                return None
        key = (
            held(self.s, c).get("object"),
            ref(target),
            face,
            round(reach),
            round(miss, 1),
        )
        if key in self.missed:
            return None
        return face, miss, key

    def adjust(self, c, op, tid):
        if op in ("board", "insert"):
            ray = self.shot(c, self.world[tid])
            if ray:
                return 15 - 8 * ray[1]
        return 0

    def transport(self, s, a, prev):
        if self.active and "release" not in self.active:
            owner = self.active["c"]
            if (
                owner in self.guard_chefs
                or ("entity", self.active["tid"]) in self.selected_locks[1 - owner]
            ):
                self.active = None
        if self.recovery:
            owner, iid, _ = self.recovery
            if (
                owner in self.guard_chefs
                or ("entity", iid) in self.selected_locks[1 - owner]
            ):
                self.recovery = None
        if self.recovery:
            c, i, end = self.recovery
            x = self.world.get(i)
            if x and not held(s, c) and x.get("heldBy") is None and self.k < end:
                self.prev = prev
                a[c] = self.go(c, x, "recover_item")
                self.tasks[c] = ("recover_item", i)
                return
            self.recovery = None
        if not self.active:
            for c, (op, tid) in enumerate(self.tasks):
                h = held(s, c)
                route = {"insert": "pot", "board": "board"}.get(op)
                if (
                    not route
                    or ref(h) in self.tried
                    or not eligible(h.get("object"), route, self.world.get(tid))
                ):
                    continue
                if prev[c][2] or s["chefs"][c]["kAction"] != "throw":
                    continue
                ray = self.shot(c, self.world[tid])
                if ray:
                    self.active = dict(
                        c=c, i=ref(h), tid=tid, route=route, start=self.k, key=ray[2]
                    )
                    self.tried.add(ref(h))
                    break
        j = self.active
        if not j:
            return
        c = j["c"]
        t = self.world.get(j["tid"])
        ch = s["chefs"][c]
        if "release" in j:
            # The thrower can already start other tasks while the projectile flies.
            return
        ray = self.shot(c, t) if t else None
        if (
            not ray
            or self.k - j["start"] > 5
            or ref(held(s, c)) != j["i"]
            or not eligible(held(s, c).get("object"), j["route"], t)
        ):
            self.active = None
            if prev[c][2]:
                a[c] = [0] * 4
            return
        self.tasks[c] = ("throw_" + j["route"], j["tid"])
        if sector(*ch["facing"]) != ray[0]:
            a[c] = [ray[0], 0, int(prev[c][2]), 0]
        elif ch["aimingThrow"] and prev[c][2]:
            a[c] = [0] * 4
            j["release"] = Release(s, c, j["route"], j["tid"], a, prev)
        else:
            a[c] = [0, 0, 1, 0]

    def after(self, n, a):
        j = self.active
        if not j or "release" not in j:
            return
        result = j["release"].check(n, a)
        if not result:
            return
        if result in ("floor", "wrong_target"):
            self.missed.add(j["key"])
            self.recovery = (j["c"], j["i"], self.k + 30)
        self.events.append(
            dict(
                event="outcome",
                route=j["route"],
                food=j["release"].food,
                outcome=result,
            )
        )
        self.active = None
