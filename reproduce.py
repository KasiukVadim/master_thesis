"""Reproduce the 256-configuration experiment from per-game wins and token costs."""

from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from random import Random
import csv
import os

os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"
import numpy as np
from fit import draw, pack, pool, train
from search import Archive, D, MASKS, N, Noise, decide, search


def dataset(split, masks=MASKS):
    """Task and room indices are local to each disjoint split."""
    cells, tasks = {}, {}
    with Path(__file__).with_name("episodes.csv").open(newline="") as file:
        for record in csv.DictReader(file):
            if record["split"] != split:
                continue
            t, kind, room, m, won, tokens = (
                int(record[k]) for k in ("task", "family", "room", "mask", "won", "tokens")
            )
            assert tasks.setdefault(t, (kind, room)) == (kind, room)
            assert (t, m) not in cells and won in (0, 1) and tokens > 0
            cells[t, m] = won, tokens
    assert set(cells) == {(t, m) for t in tasks for m in masks}
    ids = sorted(tasks)
    groups = [[t for t in ids if tasks[t][0] == k] for k in range(6)]
    rooms = [tasks[t][1] for t in ids]
    assert len(set(rooms)) == (35 if split == "test" else 12)
    assert all(len(group) == (12 if split == "test" else 4) for group in groups)
    return groups, cells, rooms


def schedule(seed, groups):
    block, start = divmod(seed - D["first"], len(D["starts"]))
    tasks = draw(groups, Random(D["seed"] + block))
    return D["starts"][start], tasks, Noise(seed)


def forks(world, start, noise, model):
    """Compare first actions at the same prefix. Then always follow rich_blind."""
    low = D["budgets"][0]
    node = Archive(start, *world[start])
    while node.spent < low and len(node.scores) < D["size"]:
        choices = node.parents()
        perm = noise[len(node.scores)]
        first = {a: node.propose(a, choices, perm) for a in choices}
        blind = decide("rich_blind", model, node, choices, low, perm)
        # Ex-post eligibility uses actual prices only for this diagnostic.
        if len(choices) > 1 and all(node.spent + world[p[2]][1] <= low for p in first.values()):
            returns, learned = [], []
            for limit in D["budgets"]:
                learned.append(decide("rich_budget", model, node, choices, limit, perm))
                scores = {}
                for action, proposal in first.items():
                    branch = node.clone()
                    completed = branch.buy(proposal, world, limit)
                    assert completed
                    while branch.spent < limit and len(branch.scores) < D["size"]:
                        parents = branch.parents()
                        order = noise[len(branch.scores)]
                        rule = decide("rich_blind", model, branch, parents, limit, order)
                        if not branch.buy(branch.propose(rule, parents, order), world, limit):
                            break
                    scores[action] = branch.best
                returns.append(scores)
            best = sum(max(row.values()) for row in returns)
            fixed = max(sum(row[a] for row in returns) for a in choices)
            actual = sum(row[a] for row, a in zip(returns, learned, strict=True))
            yield best - fixed, len(set(learned)) > 1, actual == best
        if not node.buy(first[blind], world, low):
            break


def select(model):
    groups, cells, _ = dataset("validation")
    selected = {name: [] for name in D["methods"]}
    diagnostics = []
    for seed in range(D["first"], D["first"] + D["seeds"]):
        start, tasks, noise = schedule(seed, groups)
        world = pack(tasks, cells)
        for limit in D["budgets"]:
            for name in selected:
                result, _ = search(world, start, limit, noise, name, model)
                selected[name].append(result)
        diagnostics.extend(forks(world, start, noise, model))
    return selected, diagnostics


def paired_interval(diff, rooms):
    """Resample whole search blocks and test rooms independently, keeping all pairs."""
    blocks = D["seeds"] // len(D["starts"])
    x = diff.reshape(blocks, len(D["starts"]), -1, len(rooms)).mean(axis=(1, 2)) * 100
    distinct, labels = np.unique(rooms, return_inverse=True)
    members = np.eye(len(distinct))[labels]
    rng = np.random.default_rng(D["seed"])

    def counts(n):
        return rng.multinomial(n, [1 / n] * n, size=D["bootstrap"]).astype(float)

    r = counts(len(distinct))
    b = counts(blocks) / blocks
    deltas = np.einsum("ij,ij->i", b @ (x @ members), r) / (r @ members.sum(0))
    return x.mean(), *np.quantile(deltas, [0.025, 0.975])


def report(selected, diagnostics):
    masks = {r["mask"] for rows in selected.values() for r in rows}
    assert len(masks) == 124
    _, test, rooms = dataset("test", masks)
    wins = {m: [test[t, m][0] for t in range(len(rooms))] for m in masks}
    outcomes = {}
    print("Method                  Search        Test     Tokens to improvement")
    for name, rows in selected.items():
        outcomes[name] = np.array([wins[r["mask"]] for r in rows])
        val = np.mean([r["best"] for r in rows]) / N
        cost = np.mean([r["restricted"] for r in rows])
        print(f"{name:21} {val:9.3%} {outcomes[name].mean():11.3%} {cost:18,.0f}")
    print("\nBudget             Delta (pp)     95% paired interval (pp)")
    diff = outcomes["rich_budget"] - outcomes["rich_blind"]
    for index, cap in [*enumerate(D["budgets"]), (None, "Mean")]:
        values = diff if index is None else diff[index :: len(D["budgets"])]
        d, lo, hi = paired_interval(values, rooms)
        print(f"{str(cap):16} {d:+10.3f}       [{lo:+.3f}, {hi:+.3f}]")
    changed = sum(
        a["mask"] != b["mask"]
        for a, b in zip(selected["rich_budget"], selected["rich_blind"], strict=True)
    )
    useful = [r for r in diagnostics if r[0] > 0]
    switches = sum(r[1] for r in useful)
    perfect = sum(r[2] for r in useful)
    value = np.mean([r[0] for r in diagnostics]) * 100 / (N * len(D["budgets"]))
    print(f"Different final selections: {changed}/{len(diff)}")
    print(
        f"No common optimum: {len(useful)}/{len(diagnostics)}; switched: {switches}; optimal for all budgets: {perfect}"
    )
    print(f"Mean one-step value: {value:.3f} pp")


def main():
    if not __debug__:
        raise RuntimeError("Run without -O so the integrity checks stay enabled.")
    groups, cells, _ = dataset("train")
    jobs = [(rep, groups, cells) for rep in range(D["repetitions"])]
    print("Fitting four controllers on recorded training games...", flush=True)
    with ProcessPoolExecutor(max_workers=4) as executor:
        model = pool(list(executor.map(train, jobs)))
    selected, diagnostics = select(model)
    report(selected, diagnostics)


if __name__ == "__main__":
    main()
