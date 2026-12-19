"""Fit action values by comparing continuations from identical search states."""

from collections import defaultdict
from random import Random
import numpy as np
from search import Archive, Noise, BASE, FITTED, D, SIZE, MASKS, N, available, key


def draw(ids, rng):
    return [t for group in ids for t in rng.sample(group, D["draw_per_kind"])]


def pack(ids, cells):
    assert len(set(ids)) == len(ids) == N
    return [tuple(map(sum, zip(*(cells[t, m] for t in ids)))) for m in MASKS]


def finish(node, world, cap, noise, first, options):
    action = first
    while node.spent < cap and len(node.scores) < SIZE:
        perm = noise[len(node.scores)]
        if action is None:
            options = node.parents()
            action = available(perm[0], options)
        if not node.buy(node.propose(action, options, perm), world, cap):
            break
        action = None
    return node.best


def samples(ids, cells, rng, traces):
    rows = defaultdict(list)
    for cap in D["budgets"]:
        for i in range(traces):
            world = pack(draw(ids, rng), cells)
            noise = Noise(rng.getrandbits(63))
            initial = i % SIZE
            node = Archive(initial, *world[initial])
            assert node.spent <= cap
            while node.spent < cap and len(node.scores) < SIZE:
                perm = noise[len(node.scores)]
                options = node.parents()
                if len(options) > 1:
                    actions = key(options)
                    returns = [finish(node.clone(), world, cap, noise, a, options) for a in actions]
                    avg = sum(returns) / len(actions)
                    rows[actions].append(
                        (node.features(options), node.band(cap), [v - avg for v in returns])
                    )
                choice = available(perm[0], options)
                if not node.buy(node.propose(choice, options, perm), world, cap):
                    break
    return rows


def regress(x, y, bands):
    # Coefficients shared by all bands plus deviations for each of the four bands.
    n = x.shape[1]
    if bands is not None:
        x = np.concatenate([x] + [x * (bands == b)[:, None] for b in range(4)], axis=1)
    w = np.linalg.solve(x.T @ x + np.eye(x.shape[1]) * D["shrinkage"], x.T @ y)
    common = w[:n].T
    if bands is None:
        return [common.tolist()]
    return [(common + w[n * (1 + b) : n * (2 + b)].T).tolist() for b in range(4)]


def estimate(rows, rng):
    model = {}
    for actions, data in sorted(rows.items()):
        x = np.array([r[0] for r in data], dtype=float)
        bands = np.array([r[1] for r in data])
        y = np.array([r[2] for r in data], dtype=float)
        shuffled = bands.copy()
        for stalled in (0, 1):
            for fresh in (0, 1):
                ids = np.flatnonzero((x[:, 1] == stalled) & (x[:, 2] == fresh))
                random_ids = ids.tolist()
                rng.shuffle(random_ids)
                shuffled[ids] = bands[random_ids]
        row = {}
        for method in FITTED:
            xx = x[:, :BASE] if method.startswith("base") else x
            b = None if method.endswith("blind") else shuffled if method == "shuffled" else bands
            row[method] = regress(xx, y, b)
        model[actions] = row
    return model


def pool(models):
    result = {}
    for actions in sorted(set().union(*(m.keys() for m in models))):
        result[actions] = {
            k: np.mean([m[actions][k] for m in models if actions in m], axis=0).tolist()
            for k in FITTED
        }
    return result


def train(args):
    rep, groups, cells = args
    rng = Random(D["training_seed"] + rep)
    rows = samples(groups, cells, rng, D["traces"])
    return estimate(rows, rng)
