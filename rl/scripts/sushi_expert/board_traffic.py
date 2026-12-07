"""Local navigation around a teammate actively using a chopping board."""
from heapq import heappop, heappush
from math import dist, hypot

from .navigation import V, sector


def behind_board_route(grid, pos, worker, board, target, direction):
    """Return a safe movement direction, or None to keep the normal action."""
    scale = min(grid.size)
    if dist(pos, worker) > 3 * scale:
        return None
    dx, dz = board[0] - worker[0], board[1] - worker[1]
    length = hypot(dx, dz)
    if not length:
        return None
    front = dx / length, dz / length

    def clearance(p):
        # Reserve the capsule from the cutter to the board, including their feet.
        delta = p[0] - worker[0], p[1] - worker[1]
        projection = max(0.0, min(length, sum(a * b for a, b in zip(delta, front))))
        return hypot(delta[0] - projection * front[0], delta[1] - projection * front[1])

    radius = 0.72 * scale

    def safe(a, b, *, check_floor=True):
        start = clearance(a)
        threshold = min(start, radius)
        for i in range(1, 9):
            pt = tuple(x + (y - x) * i / 8 for x, y in zip(a, b))
            if clearance(pt) < threshold - 1e-6 or (
                check_floor and grid.cell(pt) not in grid.floor
            ):
                return False
        return start >= radius or clearance(b) > start + 1e-5

    vx, vz = V[direction]
    span = scale / hypot(vx, vz)
    next_pos = pos[0] + vx * span, pos[1] + vz * span
    if safe(pos, next_pos, check_floor=False):
        return None

    start, goal = grid.cell(pos), grid.cell(target)
    approaches = {(goal[0] + x, goal[1] + z) for x, z in V} & grid.floor
    queue = [(0.0, start, 0)]
    seen = set()
    while queue:
        cost, cell, first = heappop(queue)
        if cell in seen:
            continue
        seen.add(cell)
        here = grid.center(cell) if first else pos
        if cell in approaches and first:
            return first
        for x, z in V[1:]:
            nxt = cell[0] + x, cell[1] + z
            if nxt in seen or nxt not in grid.floor:
                continue
            if (
                x
                and z
                and (
                    (cell[0] + x, cell[1]) not in grid.floor
                    or (cell[0], cell[1] + z) not in grid.floor
                )
            ):
                continue
            end = grid.center(nxt)
            if not safe(here, end):
                continue
            front_side = sum((v - w) * d for v, w, d in zip(end, worker, front)) >= 0
            penalty = 0.7 * scale if front_side and dist(end, worker) < 2 * scale else 0
            heading = first or sector(end[0] - pos[0], end[1] - pos[1])
            heappush(queue, (cost + dist(here, end) + penalty, nxt, heading))
    return 0
