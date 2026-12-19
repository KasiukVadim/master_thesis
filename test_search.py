"""Small CPU checks for accounting, controls and the public episode table."""

import unittest
from agent import Variant
from reproduce import dataset, paired_interval, schedule
from search import Archive, D, Noise, search
import numpy as np


class SearchTests(unittest.TestCase):
    def test_incomplete_probe_cannot_replace_leader(self):
        node = Archive(0, 3, 60)
        self.assertFalse(node.buy((0, 0, 1), {1: (12, 41)}, 100))
        self.assertEqual((node.spent, node.best, node.scores), (100, 3, {0: 3}))

    def test_tied_parent_preserves_first_winner(self):
        node = Archive(0, 3, 20)
        node.buy((0, 0, 1), {1: (3, 30)}, 100)
        node.buy((0, 1, 2), {2: (1, 50)}, 100)
        self.assertEqual(node.parents(), {"G": 0, "T": 1, "B": 2})
        self.assertEqual(node.leader, 0)
        self.assertEqual(node.spent, 100)

    def test_start_is_charged_and_missing_improvement_costs_full_cap(self):
        result, events = search([(1, 30)] * 256, 0, 100, Noise(1), "greedy", log_steps=True)
        self.assertEqual((result["bought"], result["restricted"], result["hit"]), (3, 100, 0))
        self.assertIsNone(events[-1]["score"])
        self.assertEqual(len({e["candidate"] for e in events}), len(events))

    def test_filter_falls_back_to_full_menu(self):
        state = ("room", ["open", "go"], False)
        agent = Variant(state, 1, "")
        for command in ["open", "go"]:
            agent.advance(command, agent.state)
        self.assertEqual(agent.menu()[0], state[1])

    def test_balanced_common_tasks(self):
        groups, cells, _ = dataset("validation")
        self.assertEqual(len(cells), 24 * 256)
        starts, panels = set(), set()
        for seed in range(D["first"], D["first"] + 4):
            start, tasks, _ = schedule(seed, groups)
            starts.add(start)
            panels.add(tuple(tasks))
            self.assertTrue(all(len(set(tasks) & set(group)) == 2 for group in groups))
        self.assertEqual(starts, {0, 1, 3, 255})
        self.assertEqual(len(panels), 1)

    def test_no_contrast(self):
        diff = np.zeros((384, 3))
        self.assertEqual(paired_interval(diff, [1, 1, 2]), (0, 0, 0))


if __name__ == "__main__":
    unittest.main()
