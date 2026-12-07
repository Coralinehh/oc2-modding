from collections import Counter
from math import hypot
from .navigation import objects, ref, held, xy

RAW = "SushiRice"
COOKED = "Pot[Cooked](SushiRice)"
FISH = "SushiFish"
CUT = "ChoppedSushiFish"
SEA = "Seaweed"


def eligible(food, route, t):
    if not t:
        return False
    if route == "board":
        return food == FISH and t.get("kind") == "ChoppingBoard" and not t["item"]
    return (
        route == "pot"
        and food == RAW
        and bool(t.get("cooking") and t.get("onStation"))
        and not t["contents"]
    )


class Release:
    def __init__(self, s, c, route, tid, action, previous):
        item = held(s, c)
        if (
            item.get("object") not in (RAW, FISH)
            or item.get("isPlate")
            or item.get("cooking")
        ):
            raise ValueError("illegal projectile")
        if not (
            s["chefs"][c]["aimingThrow"]
            and previous[c][2]
            and not action[c][2]
            and not action[c][1]
        ):
            raise ValueError("missing native aim / K release")
        self.c, self.iid, self.tid, self.route = c, ref(item), tid, route
        self.food = item["object"]
        t = objects(s).get(tid, {})
        if not eligible(self.food, route, t):
            raise ValueError("target unavailable")
        self.isolated = all(
            ref(x) == self.iid or x.get("object") != self.food for x in s["items"]
        )
        self.before = Counter(t.get("contents", []))
        self.support = ref(t.get("onStation"))
        self.start = s["frame"]
        self.air = False
        self.confounded = False
        self.trace = []

    def check(self, n, a):
        world = objects(n)
        i = world.get(self.iid, {})
        t = world.get(self.tid, {})
        peer = 1 - self.c
        self.confounded |= bool(a[peer][1] or a[self.c][1])
        free = bool(
            i
            and not i["attached"]
            and i.get("heldBy") is None
            and not i.get("onStation")
        )
        flying = free and i["pos"][1] > 0.6 and hypot(*xy(i["velocity"])) > 0.2
        self.trace.append(
            dict(
                frame=n["frame"],
                owner=i.get("heldBy"),
                station=ref(i.get("onStation")),
                pos=i.get("pos"),
                velocity=i.get("velocity"),
                target_item=ref(t.get("item")),
                contents=t.get("contents"),
                air=flying,
            )
        )
        if i and i.get("heldBy") == peer:
            return "wrong_target"
        if i.get("onStation"):
            if (
                self.route == "board"
                and ref(i["onStation"]) == self.tid
                and ref(t.get("item")) == self.iid
            ):
                return "unknown" if self.confounded else "success"
            return "wrong_target"
        if self.route == "pot" and not i and t:
            expected = self.before + Counter([self.food])
            support = world.get(self.support, {})
            if (
                Counter(t["contents"]) == expected
                and ref(t.get("onStation")) == self.support
                and ref(support.get("item")) == self.tid
                and not self.confounded
            ):
                short_release = (
                    n["frame"] == self.start + 6
                    and self.isolated
                    and not any(x.get("object") == self.food for x in n["items"])
                )
                return "success" if self.air or short_release else "unknown"
        if (
            free
            and not flying
            and abs(i["velocity"][1]) < 0.15
            and n["frame"] - self.start >= 24
        ):
            return "floor"
        self.air = flying
        if n["frame"] - self.start >= 72:
            return "not_launched" if i and i.get("heldBy") == self.c else "unknown"
        return None
