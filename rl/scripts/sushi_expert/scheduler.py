"""Story 1-2 sushi. Native target IDs are execution evidence, not policy inputs for BC."""
from collections import Counter
from itertools import product
from math import dist
from .navigation import Navigation, Grid, held, ref, xy
from .evidence import RAW, COOKED, FISH, CUT, SEA

RECIPE = Counter([COOKED, FISH, SEA])


class PipelineExpert(Navigation):
    def act(self, s):
        self.s = s
        self.grid = Grid(s)
        self.k += 1
        self.intent = [None, None]
        chefs = s["chefs"]
        pos = [xy(ch["pos"]) for ch in chefs]
        for c in range(2):
            self.stalled[c] = (
                self.stalled[c] + 1
                if self.last and self.prev[c][0] and dist(pos[c], self.last[c]) < 0.035
                else 0
            )
        self.last = pos
        st = s["stations"]["list"]
        items = s["items"]
        byid = {ref(x): x for x in items}
        boards = [x for x in st if x["kind"] == "ChoppingBoard"]
        pots = [x for x in items if x.get("cooking") and x.get("onStation")]
        dishes = [
            x
            for x in items
            if x.get("isPlate") and not (Counter(x["contents"]) - RECIPE)
        ]
        reachable_dishes = [
            p for p in dishes if p.get("onStation") or p.get("heldBy") is not None
        ]
        # Reserve physical plates across steps. Returned stack members are not loose plates.
        lanes = getattr(self, "lanes", [])
        eligible = {ref(p): p for p in reachable_dishes}
        lanes = [i for i in lanes if i in eligible]
        ordered = sorted(reachable_dishes, key=lambda p: (-len(p["contents"]), ref(p)))
        for p in ordered:
            if ref(p) not in lanes:
                lanes.append(ref(p))
        self.lanes = lanes[:3]
        orders = s["orders"]["active"]
        if any(Counter(o["contents"]) != RECIPE for o in orders):
            raise ValueError("unrecognized Story 1-2 recipe")
        capacity = 3 if orders else 0
        prepared = {food: sum(food in x["contents"] for x in dishes) for food in RECIPE}
        prepared[COOKED] += sum(bool(x["contents"]) for x in pots) + sum(
            x["object"] == RAW for x in items
        )
        prepared[FISH] += sum(x["object"] in (FISH, CUT) for x in items)
        prepared[SEA] += sum(x["object"] == SEA for x in items)
        ready = [
            x
            for x in pots
            if x["contents"] == [RAW]
            and x["cooking"]["state"] in ("Completed", "OverDoing")
        ]
        stoves = {ref(x) for x in st if x["kind"] == "Hob"}
        hot = [p for p in ready if ref(p.get("onStation")) in stoves]
        vacant_hobs = [x for x in st if ref(x) in stoves and not x["item"]]
        empty = [x for x in st if x["kind"] == "Counter" and not x["item"]]
        world = {ref(x): x for x in st + items}

        def resources(t):
            if not t:
                return set()
            ids = (ref(t), ref(t.get("onStation")), ref(t.get("item")))
            return {("entity", i) for i in ids if i is not None}

        reserved = [set(), set()]
        active = getattr(self, "active", None)
        if active:
            reserved[active["c"]].update(resources(world.get(active["tid"])))
        recovery = getattr(self, "recovery", None)
        if recovery:
            owner, iid, end = recovery
            if self.k < end and not held(s, owner):
                reserved[owner].update(resources(world.get(iid)))
        choices = []
        for c in range(2):
            opts = [(0, "idle", None, 0, frozenset(), None)]
            h = held(s, c)

            def offer(op, targets, value, role, key=1, extra=(), follow=None):
                for t in targets:
                    token = (op, ref(t))
                    rescue = op.startswith("guard_")
                    d = dist(pos[c], xy(t.get("center") or t["pos"]))
                    rank = value - d * 1.25 + (5 if token == self.tasks[c] else 0)
                    pref = (c, op, ref(t))
                    if pref not in self.tie_preference:
                        self.tie_preference[pref] = self.r.uniform(-0.35, 0.35)
                    rank += self.tie_preference[pref] + self.adjust(*pref)
                    locks = resources(t).union(extra, resources(follow))
                    if not rescue and locks & reserved[1 - c]:
                        continue
                    previous = self.reservations[c]
                    if (op, ref(t), ref(follow)) == previous[
                        "plan"
                    ] and self.k < previous["until"]:
                        rank += 10
                    # Continue to the reserved ingredient once the plate is in hand.
                    if (
                        h.get("isPlate")
                        and ref(h) == previous["plan"][1]
                        and ref(t) == previous["plan"][2]
                    ):
                        rank += 18
                    opts.append((rank, op, t, key, frozenset(locks), follow))

            available = [
                p for p in dishes if p.get("onStation") and p.get("heldBy") is None
            ]

            def plates_for(food):
                return [
                    p
                    for p in available
                    if ref(p) in self.lanes
                    and food not in p["contents"]
                    and len(p["contents"]) < 3
                ]

            def partners(p):
                have = Counter(p["contents"])
                return [
                    q
                    for q in available
                    if ref(q) != ref(p)
                    and q["contents"]
                    and have
                    and not ((have + Counter(q["contents"])) - RECIPE)
                ]

            # A hot pot has one owner. Freeing a hand also reserves the pot,
            # so the partner can work elsewhere or protect another burner.
            for pot in hot:
                cooking = pot["cooking"]
                urgency = 1000 + 12 * cooking["progress"] / cooking["cookingTime"]
                if (
                    h.get("isPlate")
                    and not (Counter(h["contents"]) - RECIPE)
                    and COOKED not in h["contents"]
                ):
                    offer("guard_plate_rice", [pot], urgency + 12, None)
                elif not h:
                    offer("guard_lift_pot", [pot], urgency, None)
                else:
                    for counter in empty:
                        onward = dist(xy(counter["center"]), xy(pot["pos"]))
                        offer(
                            "guard_clear_hand",
                            [counter],
                            urgency - 50 - 2 * onward,
                            None,
                            follow=pot,
                        )
            if h.get("cooking"):
                if h["contents"] == [RAW] and h["cooking"]["state"] in (
                    "Completed",
                    "OverDoing",
                ):
                    offer("pour_safe_pot", plates_for(COOKED), 165, None)
                    offer("park_safe_pot", empty, 95, None)
                elif not h["contents"]:
                    offer("restore_pot", vacant_hobs, 150, None)
            if not h and vacant_hobs:
                offer(
                    "retrieve_empty_pot",
                    [
                        p
                        for p in pots
                        if not p["contents"] and ref(p.get("onStation")) not in stoves
                    ],
                    130,
                    None,
                )
            if h.get("isPlate"):
                content = h["contents"]
                if Counter(content) == RECIPE and orders:
                    offer(
                        "deliver",
                        [x for x in st if x["kind"] == "ServingWindow"],
                        160,
                        None,
                    )
                else:
                    for q in partners(h):
                        offer("merge_plates", [q], 143 + len(q["contents"]), None)
                    if COOKED not in content:
                        offer("plate_rice", ready, 151, None)
                    if FISH not in content:
                        offer(
                            "plate_fish",
                            [
                                x
                                for x in items
                                if x["object"] == CUT and x.get("onStation")
                            ],
                            111,
                            None,
                        )
                    if SEA not in content:
                        offer(
                            "plate_sea",
                            [
                                x
                                for x in items
                                if x["object"] == SEA and x.get("onStation")
                            ],
                            108,
                            None,
                        )
                    offer("park_plate", empty, 50, None)
            elif h.get("object") == RAW:
                offer(
                    "insert",
                    [
                        p
                        for p in pots
                        if not p["contents"] and ref(p.get("onStation")) in stoves
                    ],
                    100,
                    None,
                )
            elif h.get("object") == FISH:
                offer("board", [b for b in boards if not b["item"]], 120, None)
                offer("stage_raw_fish", empty, 36, None)
            elif h.get("object") in (CUT, SEA):
                food = FISH if h["object"] == CUT else SEA
                for p in plates_for(food):
                    offer("assemble", [p], 101 + 24 * len(p["contents"]), None)
                # A legal plate can already be reserved by the partner.
                # Keep a lower-ranked staging option in the joint assignment.
                offer("stage_food", empty, 52, None)
            elif not h:
                for p in available:
                    contents = p["contents"]
                    if Counter(contents) == RECIPE and orders:
                        offer("take_meal", [p], 155, None)
                    elif partners(p):
                        if all(ref(p) < ref(q) for q in partners(p)):
                            offer(
                                "take_merge_plate",
                                [p],
                                132,
                                None,
                                extra=[("service", "merge")],
                            )
                    if ref(p) in self.lanes:
                        plate_pos = xy(p["pos"])
                        for src in items:
                            if (
                                not src.get("onStation")
                                or src.get("heldBy") is not None
                            ):
                                continue
                            if src in ready and COOKED not in contents:
                                op, value = "get_rice_plate", 142
                            elif src["object"] == CUT and FISH not in contents:
                                op, value = "get_fish_plate", 114
                            elif src["object"] == SEA and SEA not in contents:
                                op, value = "get_sea_plate", 112
                            else:
                                continue
                            onward = dist(plate_pos, xy(src["pos"]))
                            offer(
                                op,
                                [p],
                                value + 3 * len(contents) - 1.25 * onward,
                                None,
                                follow=src,
                            )
                for food, kind in ((SEA, SEA), (FISH, CUT)):
                    staged = [
                        i
                        for i in items
                        if i["object"] == kind
                        and i.get("onStation")
                        and i.get("heldBy") is None
                    ]
                    if plates_for(food):
                        offer(
                            "recover_staged",
                            staged,
                            103,
                            False if food == FISH else None,
                        )
                board_ids = {ref(b) for b in boards}
                if any(not b["item"] for b in boards):
                    offer(
                        "retrieve_raw_fish",
                        [
                            x
                            for x in items
                            if x["object"] == FISH
                            and x.get("onStation")
                            and ref(x["onStation"]) not in board_ids
                        ],
                        112,
                        False,
                    )
                for b in boards:
                    x = byid.get(ref(b["item"]), {})
                    if x.get("object") == FISH:
                        offer("chop", [b], 129, False, key=2)
                    if x.get("object") == CUT and plates_for(FISH):
                        offer("take_cut", [b], 106, False)
                for food, name, priority, role in [
                    (COOKED, "rice", 97, True),
                    (FISH, "fish", 95, False),
                    (SEA, "seaweed", 86, None),
                ]:
                    if prepared[food] < capacity and (
                        food != COOKED or any(not p["contents"] for p in pots)
                    ):
                        raw = RAW if food == COOKED else food
                        offer(
                            "fetch_" + name,
                            [x for x in st if x.get("dispenses") == raw],
                            priority,
                            role,
                            extra=[("supply", food)],
                        )
                if len(self.lanes) < capacity:
                    offer(
                        "take_stack",
                        [x for x in items if x.get("stackSize", 0) > 0],
                        98,
                        None,
                    )
            else:
                offer("free_hand", empty, 45, None)
            choices.append(opts)
        # Enforce exclusivity on the two plans that actually execute. An
        # unselected alternative must never reserve the other chef's target.
        pair = max(
            (ab for ab in product(*choices) if not ab[0][4] & ab[1][4]),
            key=lambda ab: (
                sum(o[1].startswith("guard_") for o in ab),
                sum(o[0] for o in ab),
            ),
        )
        self.guard_chefs = {c for c, o in enumerate(pair) if o[1].startswith("guard_")}
        self.selected_locks = [o[4] for o in pair]
        result = []
        for c, (_, op, t, key, _, follow) in enumerate(pair):
            plan = (op, ref(t), ref(follow))
            if self.reservations[c]["plan"] != plan:
                self.reservations[c] = {"plan": plan, "until": self.k + 12}
            token = (op, ref(t))
            self.tasks[c] = token
            action = self.go(c, t, op, key) if t else [0] * 4
            if t and not self.intent[c]:
                self.intent[c] = (op, ref(t), None)
            result.append(action)
        self.prev = [a[:] for a in result]
        return result
