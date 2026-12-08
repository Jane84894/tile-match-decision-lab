from collections import Counter
from random import Random
import unittest

import long_search
import posterior
import solver


class OpeningTests(unittest.TestCase):
    def test_favors_the_observed_three_click_clear(self):
        cards = [{"x": 500 + 59*i, "y": 400, "kind": kind}
                 for i, kind in enumerate((8, 4, 4, 4))]
        result = long_search.search(cards, Counter(), opening=True)
        move = result["move"]
        self.assertEqual(move["strategy"], "opening_clear")
        self.assertEqual(move["card"]["kind"], 4)
        self.assertEqual(move["first_clear_steps"], 3.0)
        self.assertEqual(move["first_clear_rate"], 1.0)

    def test_rejects_conflicting_flip_and_transfers_the_matching_pile(self):
        memory = {"flip_prediction": {"theme": "green", "point": [42, 100], "track": 7,
            "particles": [
                {"exposed": [2], "queues": {"7": [2, 9], "8": [0]}},
                {"exposed": [3], "queues": {"7": [3, 4], "8": [1]}},
            ]}}
        observed = [{"x": 45, "y": 100, "track_id": 12, "kind": 2}]
        result = posterior.update(memory, "green", (42, 100), observed, {8, 12})
        self.assertEqual(result["retained"], 1)
        self.assertEqual(result["rejected"], 1)
        self.assertEqual(memory["posterior"]["particles"], [{"8": [0], "12": [9]}])

    def test_world_conditioning_preserves_tile_counts_and_known_labels(self):
        cards = [{"track_id": 12, "blind_pile_len": 2}, {"track_id": 8, "blind_pile_len": 1}]
        world = [[6, 0.0, 0.0, 0, 0, 0], [8, 0.0, 0.0, 0, 0, 1],
                 [4, 0.0, 0.0, 1, 0, -1], [1, 0.0, 0.0, 1, 1, -1],
                 [2, 0.0, 0.0, 8, 0, -1], [9, 0.0, 0.0, 2, 0, -1]]
        old_counts = Counter(node[0] for node in world)
        posterior.condition_world(world, cards, 1, {"12": [9, 2], "8": [1]})
        self.assertEqual([node[0] for node in world], [6, 8, 4, 9, 2, 1])
        self.assertEqual(Counter(node[0] for node in world), old_counts)

    def test_inventory_deficit_does_not_extend_a_measured_blind_pile(self):
        cards = [{"x": 0, "y": 0, "kind": 0, "blind_pile_len": 2, "stack_depth": 9}]
        tray = Counter({1: 1})
        dag = solver.build_dag(cards, ())
        world = solver._sample_determinized_world(cards, tray, (), (), dag, Random(14))
        self.assertEqual([node[3] for node in world], [0, 1, 2])
        self.assertEqual(world.unplaced, 2)

    def test_blind_queue_can_be_tracked_alongside_other_hidden_children(self):
        cards = [{"x": 100, "y": 100, "kind": 0, "track_id": 7, "blind_pile_len": 2}]
        hints = [{"x": 100, "y": 70, "kind": 1, "confidence": 1.0, "blockers": [0],
                  "parent_nodes": [0], "unknown_blockers": 1}]
        dag = solver.build_dag(cards, hints)
        world = solver._sample_determinized_world(cards, Counter(), hints, (), dag, Random(8))
        self.assertEqual(posterior._chains(world, cards, 1), {"7": [3, 4]})

    def test_inconsistent_blind_reveal_keeps_the_other_piles(self):
        memory = {"flip_prediction": {"theme": "green", "point": [42, 100], "track": 7,
            "particles": [
                {"exposed": [2], "queues": {"7": [2, 9], "8": [0]}},
                {"exposed": [3], "queues": {"7": [3, 4], "8": [1]}},
            ]}}
        observed = [{"x": 45, "y": 100, "track_id": 12, "kind": 10}]
        result = posterior.update(memory, "green", (42, 100), observed, {8, 12})
        self.assertEqual(result["rebuilt_pile"], True)
        self.assertEqual(memory["posterior"]["particles"], [{"8": [0]}, {"8": [1]}])

    def test_partial_reveal_downweights_instead_of_rejecting_all_samples(self):
        memory = {"flip_prediction": {"theme": "green", "point": [42, 100], "track": 7,
            "particles": [
                {"exposed": [2], "queues": {"8": [5]}},
                {"exposed": [2, 3], "queues": {"8": [6]}},
            ]}}
        result = posterior.update(memory, "green", (42, 100), [], {8})
        self.assertEqual(result["retained"], 2)
        self.assertGreater(memory["posterior"]["weights"][0], memory["posterior"]["weights"][1])
