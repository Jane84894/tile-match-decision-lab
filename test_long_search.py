from collections import Counter
from pathlib import Path
from random import Random
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import long_search
import tracking
import vision


class LongSearchTests(unittest.TestCase):
    def test_shortcuts_do_not_see_hidden_kinds(self):
        labels = [(2, 3, 4, 0, 2, 1, 2, 3, 3, 4, 4),
                  (2, 3, 4, 2, 0, 1, 2, 3, 3, 4, 4)]
        parents = (0, 0, 0, 2, 4, 6, 6, 6, 6, 6, 6)
        worlds = [[[kind, 0.0, 0.0, parents[i], 0, i] for i, kind in enumerate(row)] for row in labels]
        scores = long_search.exact_observation_scores(worlds, Counter({0: 2, 1: 2}), (0, 1, 2))
        self.assertEqual(scores, {0: 0.5, 1: 1.0, 2: 1.0})

    def test_recovery_searches_the_saved_pause_without_manual_suggestion(self):
        frame = Path(__file__).resolve().parent.parent / "second-round-stall.jpeg"
        if not frame.exists():
            self.skipTest("requires the saved real-game pause frame")
        with TemporaryDirectory() as tmp:
            state = vision.recover(frame, frame, memory_path=Path(tmp) / "tracking.json", adaptive=True)
        self.assertTrue(state["stable"])
        self.assertEqual(state["tracking"]["tracked_bright"], state["visible"])
        self.assertGreater(state["tracking"]["tracked_dark"], 0)
        self.assertGreaterEqual(len(state["long_search"]["stages"]), 2)
        self.assertGreaterEqual(state["long_search"]["stages"][-1]["reached"], 24)
        self.assertEqual((state["move"]["card"]["x"], state["move"]["card"]["y"]), (876, 505))
        self.assertTrue(any(row.get("long_search") for row in state["rankings"]))

    def test_recovery_does_not_fall_back_to_zero_score_filling_sixth_slot(self):
        card = {"x": 500, "y": 330, "kind": 4}
        old_move = {"card": card, "strategy": "ml_policy", "modeled_score": 0.0}
        tray = Counter({0: 2, 1: 2, 2: 1})
        result = {"move": None, "candidates": {0: {"score": 0.0, "dead": 1.0}}, "stages": []}
        with patch.object(long_search, "search", return_value=result):
            move, _ = vision._adaptive_move([card], tray, (), (), [], {}, old_move, True)
        self.assertIsNone(move)

    def test_difficult_positions_raise_search_depth(self):
        settings = long_search.search_limits(5, 9, recovery=True)
        self.assertGreaterEqual(settings[-1], 28)
        self.assertLess(long_search.search_limits(0, 15, recovery=False)[-1], settings[-1])

    def test_all_zero_full_search_still_tries_to_clear_the_tray(self):
        kinds = (0, 0, 0, 1, 2)
        cards = [{"kind": kind} for kind in kinds]
        world = [[kind, 0.0, 0.0, 0, 0, i] for i, kind in enumerate(kinds)]
        result = long_search.search(cards, Counter(), samples=[world])
        self.assertEqual(result["objective"], "next_clear")
        self.assertEqual(result["move"]["card"]["kind"], 0)
        self.assertEqual(result["move"]["first_clear_steps"], 3.0)

    def test_unplaced_inventory_disables_exact_endgame_credit(self):
        kinds = (0, 0, 0, 1)
        cards = [{"kind": kind} for kind in kinds]
        samples = long_search.sample_worlds(cards, Counter(), (), (), 5)
        result = long_search.search(cards, Counter(), samples=samples)
        self.assertEqual(result["incomplete_worlds"], 5)
        self.assertTrue(all(stage["method"] != "observation_exact" for stage in result["stages"]))
        self.assertTrue(all(row["cleared"] == 0 for row in result["candidates"].values()))

    def test_root_actions_each_cycle_through_the_same_samples(self):
        class RecordedWorld(long_search.World):
            def __init__(self, label):
                super().__init__([[0, 0, 0, 0, 0, 0], [1, 0, 0, 0, 0, 1], [label, 0, 0, 2, 0, -1]])
                self.visits = Counter()

            def advance(self, removed, available, action):
                if removed == 0:
                    self.visits[action] += 1
                return super().advance(removed, available, action)

        worlds = [RecordedWorld(kind) for kind in (0, 1, 2, 3, 4, 5)]
        long_search._search_stage(worlds, Counter({0: 1}), [(0, 0), (1, 1)], {0: 4, 1: 0},
                                  1, 13, float("inf"), Random(42), opening=True)
        for action in (0, 1):
            counts = [world.visits[action] for world in worlds]
            self.assertLessEqual(max(counts) - min(counts), 1)


class TrackerTests(unittest.TestCase):
    def card(self, x, y, kind):
        return {"x": x, "y": y, "kind": kind}

    def test_matches_jitter_and_does_not_reuse_clicked_track_for_revealed_tile(self):
        memory = {}
        original = [self.card(500, 330, 1), self.card(600, 330, 2)]
        dark = [{**self.card(500, 330, 4), "confidence": 0.88}]
        tracking.observe(memory, "green", original, dark, fingerprint="before")
        before_id = original[0]["track_id"]
        unaffected_id = original[1]["track_id"]
        replacement = [self.card(503, 332, 4), self.card(604, 330, 2)]
        stats = tracking.observe(memory, "green", replacement, None, fingerprint="after", clicked=(500, 330))
        self.assertNotEqual(replacement[0]["track_id"], before_id)
        self.assertEqual(replacement[1]["track_id"], unaffected_id)
        self.assertEqual(stats["verified_dark_labels"], 1)

    def test_extra_calls_on_same_frame_do_not_overcount_dark_matches(self):
        memory = {}
        for _ in range(2):
            dark = [{**self.card(530, 330, 4), "confidence": 0.88}]
            stats = tracking.observe(memory, "green", [self.card(500, 330, 1)], dark,
                                     fingerprint="same-frame")
        self.assertEqual(dark[0]["frames_seen"], 1)
        self.assertEqual(stats["tracked_dark"], 1)

    def test_stationary_kind_conflict_is_not_a_reveal(self):
        memory = {}
        original = [self.card(500, 330, 1), self.card(600, 330, 2)]
        tracking.observe(memory, "green", original, None, fingerprint="before")
        current = [self.card(505, 330, 3), self.card(602, 330, 4)]
        stats = tracking.observe(memory, "green", current, None, fingerprint="after", clicked=(500, 330))
        self.assertEqual(stats["reveal_tracks"], [current[0]["track_id"]])
        self.assertEqual(stats["kind_conflicts"], 1)
