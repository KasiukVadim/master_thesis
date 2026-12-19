"""One-bit search. Only the simulator can reveal a newly paid score."""

from bisect import bisect_right
from math import log, sqrt
from random import Random

D = {
    "seed": 191257,
    "seeds": 128,
    "first": 8100,
    "budgets": [1200000, 2400000, 4800000],
    "draw_per_kind": 2,
    "starts": [0, 1, 3, 255],
    "traces": 512,
    "repetitions": 4,
    "training_seed": 47091,
    "ucb": 0.65,
    "shrinkage": 12,
    "bins": [2, 4, 7],
    "size": 256,
    "methods": [
        "rich_budget",
        "rich_blind",
        "base_budget",
        "base_blind",
        "shuffled",
        "greedy",
        "neutral",
        "branch",
        "random_strategy",
        "cycle",
        "uniform",
        "initial",
    ],
    "bootstrap": 10000,
}
N = 6 * D["draw_per_kind"]
SIZE = D["size"]
MASKS = range(SIZE)


BITS = tuple(1 << j for j in range(8))
NEIGHBORS = [[m ^ b for b in BITS] for m in MASKS]
PRIORITY = {"greedy": "GTB", "neutral": "TGB", "branch": "BGT", "cycle": "GTB"}
FITTED = ("rich_budget", "rich_blind", "base_budget", "base_blind", "shuffled")
FEATURES = (
    "intercept",
    "stalled",
    "fresh",
    "gap_second",
    "gap_branch",
    "free_G",
    "free_T",
    "free_B",
    "gain_3",
    "age",
)
BASE = 3


class Noise:
    """One shared random order for uniform sampling, common tie breaks by step."""

    def __init__(self, seed):
        self.rng = Random(seed)
        self.uniform = self.rng.sample(MASKS, SIZE)
        self.steps = [None]

    def __getitem__(self, step):
        while len(self.steps) <= step:
            self.steps.append(
                (self.rng.sample("GTB", 3), self.rng.sample(range(8), 8), self.uniform)
            )
        return self.steps[step]


class Archive:
    """All completed candidates. Only buy() may access the outcome table."""

    __slots__ = ("scores", "leader", "best", "age", "counts", "gains", "spent", "recent")

    def __init__(self, start, score, cost):
        self.scores = {start: score}
        self.leader = start
        self.best = score
        self.age = 0
        self.spent = cost
        self.counts = [0] * 8
        self.gains = [0] * 8
        self.recent = (score,)

    def clone(self):
        other = object.__new__(Archive)
        other.scores = self.scores.copy()
        other.leader = self.leader
        other.best = self.best
        other.age = self.age
        other.spent = self.spent
        other.counts = self.counts.copy()
        other.gains = self.gains.copy()
        other.recent = self.recent
        return other

    def free(self, parent):
        return [i for i, m in enumerate(NEIGHBORS[parent]) if m not in self.scores]

    def parents(self):
        """G: first leader. T: latest tie. B: strongest strictly worse candidate."""
        choices = {}
        below = -1
        for p, v in self.scores.items():
            if v < self.best and v <= below:
                continue
            if all(m in self.scores for m in NEIGHBORS[p]):
                continue
            if p == self.leader:
                choices["G"] = p
            elif v == self.best:
                choices["T"] = p
            else:
                below = v
                choices["B"] = p
        return choices

    def features(self, choices):
        fresh = any(not self.counts[i] for i in self.free(self.leader))
        second = max((v for m, v in self.scores.items() if m != self.leader), default=self.best)
        weaker = self.scores[choices["B"]] if "B" in choices else self.best
        return [
            1.0,
            float(self.age >= 2),
            float(fresh),
            (self.best - second) / N,
            (self.best - weaker) / N,
            *(len(self.free(choices[a])) / 8 if a in choices else 0.0 for a in "GTB"),
            (self.best - self.recent[0]) / N,
            min(self.age, 8) / 8,
        ]

    def band(self, cap):
        """Estimate how many more evaluations fit at the observed mean price."""
        return bisect_right(D["bins"], (cap - self.spent) * len(self.scores) / self.spent)

    def propose(self, action, options, perm, cycle=False):
        if action == "U":
            return None, None, next(i for i in perm[2] if i not in self.scores)
        parent = options[action]
        order = [j for j in perm[1] if NEIGHBORS[parent][j] not in self.scores]
        if cycle:
            arm = min(order, key=lambda k: (k - (len(self.scores) - 1)) % 8)
        else:
            c = self.counts
            arm = next((k for k in order if not c[k]), None)
            if arm is None:
                bonus = D["ucb"] * sqrt(log(1 + sum(c)))
                arm = max(order, key=lambda k: self.gains[k] / c[k] + bonus / sqrt(c[k]))
        return parent, arm, NEIGHBORS[parent][arm]

    def buy(self, proposal, world, cap):
        """An incomplete query exhausts the budget and reveals no result."""
        parent, arm, candidate = proposal
        assert candidate not in self.scores
        score, cost = world[candidate]
        assert cost > 0
        if self.spent + cost > cap:
            self.spent = cap
            return False
        self.spent += cost
        self.scores[candidate] = score
        if arm is not None:
            self.counts[arm] += 1
            self.gains[arm] += int(score > self.scores[parent])
        if score > self.best:
            self.leader = candidate
            self.best = score
            self.age = 0
        else:
            self.age += 1
        self.recent = (*self.recent[-3:], self.best)
        return True


def key(options):
    return "".join(a for a in "GTB" if a in options)


def available(order, choices):
    return next(x for x in order if x in choices)


def predict(model, method, actions, features, band=None):
    if len(actions) == 1 or actions not in model:
        return actions[0]
    row = model[actions][method]
    weights = row[0 if method.endswith("blind") else band]
    x = features[:BASE] if method.startswith("base") else features
    values = [sum(a * b for a, b in zip(w, x, strict=True)) for w in weights]
    return actions[max(range(len(actions)), key=values.__getitem__)]


def decide(method, model, node, options, cap, perm):
    if method == "uniform":
        return "U"
    if method in FITTED:
        band = None if method.endswith("blind") else node.band(cap)
        return predict(model, method, key(options), node.features(options), band)
    if method == "random_strategy":
        return available(perm[0], options)
    return available(PRIORITY[method], options)


def search(world, start, cap, noise, method, model=None, log_steps=False):
    first, cost = world[start]
    assert 0 < cost <= cap
    node = Archive(start, first, cost)
    hit = None
    logbook = []
    complete_cost = cost
    while method != "initial" and len(node.scores) < SIZE and node.spent < cap:
        step = len(node.scores)
        perm = noise[step]
        options = node.parents()
        action = decide(method, model, node, options, cap, perm)
        proposal = node.propose(action, options, perm, method == "cycle")
        if log_steps:
            entry = dict(
                step=step,
                before=node.spent,
                state=key(options),
                features=node.features(options),
                band=node.band(cap),
                options=options,
                action=action,
                parent=proposal[0],
                arm=proposal[1],
                candidate=proposal[2],
                previous=node.leader,
            )
        ok = node.buy(proposal, world, cap)
        if log_steps:
            logbook.append(
                dict(
                    **entry,
                    complete=ok,
                    score=node.scores.get(proposal[2]),
                    best=node.best,
                    leader=node.leader,
                    cumulative=node.spent,
                    cost=node.spent - entry["before"],
                )
            )
        if not ok:
            break
        complete_cost = node.spent
        if hit is None and node.best > first:
            hit = node.spent
    result = dict(
        method=method,
        limit=cap,
        start=start,
        initial=first,
        mask=node.leader,
        best=node.best,
        spent=node.spent,
        completed_cost=complete_cost,
        bought=len(node.scores),
        hit=int(hit is not None),
        restricted=cap if hit is None else hit,
    )
    return result, logbook
