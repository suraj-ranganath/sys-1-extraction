"""Close the exact prompt and answer budget gap with minimum independent background draws."""

from itertools import combinations


def match(data, counts):
    """Choose at most four same-family draws. Inspect only lengths, never target values."""

    def gap(i):
        return sum(x[i] for x in counts["twins"]) - sum(x[i] for x in counts["control"])

    dx, dy = gap(0), gap(1)
    if (dx, dy) == (0, 0):
        return {}
    moves = {}
    for i, a in enumerate(data["common"]):
        for j, b in enumerate(data["pool"]):
            if a["family"] != b["family"]:
                continue
            x = counts["pool"][j][0] - counts["common"][i][0]
            y = counts["pool"][j][1] - counts["common"][i][1]
            if x * dx >= 0 and y * dy >= 0:
                moves.setdefault((x, y), (i, j))

    def unique(seq):
        return len({i for i, _ in seq}) == len({j for _, j in seq}) == len(seq)

    if (dx, dy) in moves:
        return dict([moves[dx, dy]])
    for (x, y), move in moves.items():
        alt = moves.get((dx - x, dy - y))
        if alt and unique((move, alt)):
            return dict([move, alt])
    # Start with changes which make substantial progress along both dimensions.
    options = sorted(
        moves, key=lambda z: -min(abs(z[0]) / max(abs(dx), 1), abs(z[1]) / max(abs(dy), 1))
    )[:2500]
    pairs = {}
    for a, b in combinations(options, 2):
        x, y = a[0] + b[0], a[1] + b[1]
        if abs(x) > abs(dx) or abs(y) > abs(dy):
            continue
        pair = (moves[a], moves[b])
        if not unique(pair):
            continue
        alt = moves.get((dx - x, dy - y))
        if alt and unique((*pair, alt)):
            return dict([*pair, alt])
        pairs.setdefault((x, y), pair)
    for (x, y), pair in pairs.items():
        other = pairs.get((dx - x, dy - y))
        if other and unique((*pair, *other)):
            return dict([*pair, *other])
    raise ValueError("No exact token match in background pool")
