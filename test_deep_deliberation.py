"""Unit tests for Global Icon Atlas, online occlusion self-calibration, and CVaR deep search."""
from collections import Counter
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

import atlas
import long_search
import replay_arena
import solver
import tracking


class DeepDeliberationTests(unittest.TestCase):
    def test_atlas_save_load_merge_and_highres_bank(self):
        with TemporaryDirectory() as tmp:
            atlas_path = Path(tmp) / "test_atlas.npz"
            data = atlas.empty_atlas()
            icon_a24 = np.full((24, 24, 3), (40, 180, 220), dtype=np.float32)
            icon_a48 = np.full((48, 48, 3), (40, 180, 220), dtype=np.float32)
            icon_a48[12:36, 12:36] = (20, 40, 240)
            icon_b24 = np.full((24, 24, 3), (220, 90, 40), dtype=np.float32)
            icon_b48 = np.full((48, 48, 3), (220, 90, 40), dtype=np.float32)
            icon_b48[10:38, 18:30] = (240, 240, 30)

            upd, add = atlas.merge_observations(data, "green", [icon_a24, icon_b24], [icon_a48, icon_b48])
            self.assertEqual((upd, add), (0, 2))
            upd2, add2 = atlas.merge_observations(data, "green", [icon_a24 + 2.0], [icon_a48 + 2.0])
            self.assertEqual((upd2, add2), (1, 0))
            atlas.save_atlas(data, atlas_path)

            reloaded = atlas.load_atlas(atlas_path)
            self.assertEqual(len(reloaded["green"]["icons24"]), 2)
            self.assertEqual(reloaded["green"]["counts"], [2, 1])
            p48, g48 = atlas.build_highres_bank([icon_a24, icon_b24], reloaded["green"])
            self.assertEqual(p48.shape, (2, 48, 48, 3))
            self.assertEqual(g48.shape, (2, 48, 48))
            self.assertGreater(float(g48[0].max()), 10.0)

    def test_online_occlusion_self_calibration_records_missed_unlock(self):
        memory = {}
        cards = [{"x": 600, "y": 400, "kind": 1}, {"x": 700, "y": 400, "kind": 2}]
        hints = [{"x": 600, "y": 371, "kind": 3, "layer": 1, "parent_nodes": [0], "unknown_blockers": 0}]
        tracking.record_expected_unlocks(memory, "green", (600, 400), cards, hints, clicked_index=0)
        # Click happened, card 0 is gone, but (600, 371) did NOT flip bright!
        cal = tracking.calibrate_occlusion(memory, "green", (600, 400), [{"x": 700, "y": 400, "kind": 2}])
        self.assertEqual(cal["expected"], 1)
        self.assertEqual(cal["unlocked"], 0)
        self.assertEqual(cal["missed"], 1)
        self.assertEqual(cal["overrides_active"], 1)
        ov = memory["occlusion_overrides"]["green"][0]
        self.assertEqual((ov["x"], ov["y"]), (600.0, 371.0))
        self.assertEqual(ov["extra_unknown"], 1)

        # Once the tile later actually flips bright, its override clears automatically.
        tracking.record_expected_unlocks(memory, "green", (700, 400), [{"x": 700, "y": 400, "kind": 2}], [], clicked_index=0)
        cal2 = tracking.calibrate_occlusion(memory, "green", (700, 400), [{"x": 602, "y": 372, "kind": 3}])
        self.assertEqual(cal2["overrides_active"], 0)

    def test_probabilistic_dark_hint_excluded_from_deterministic_chains_and_endgame(self):
        cards = [{"x": 500, "y": 300, "kind": 1}, {"x": 560, "y": 300, "kind": 1}]
        ironclad = {"x": 500, "y": 271, "kind": 3, "confidence": 0.94, "certainty_tier": "ironclad", "parent_nodes": [0]}
        prob = {"x": 560, "y": 271, "kind": 3, "confidence": 0.94, "certainty_tier": "probabilistic", "parent_nodes": [1]}
        tray = Counter({1: 1, 3: 1})
        self.assertIsNotNone(solver.solve_endgame(cards, tray, hints=[ironclad, {**prob, "certainty_tier": "ironclad"}]))
        self.assertIsNone(solver.solve_endgame(cards, tray, hints=[ironclad, prob]))
        paths = solver.unlock_paths(cards, tray, [prob])
        self.assertEqual(paths, {})

    def test_expanded_exact_endgame_solves_30_tiles(self):
        # 10 triples (30 cards) cleanly arranged across 10 bright cards + 20 L1/L2 ironclad dark cards.
        cards = [{"x": 480 + i * 40, "y": 500, "kind": i % 5} for i in range(10)]
        hints = []
        for i in range(10):
            hints.append({"x": 480 + i * 40, "y": 470, "kind": i % 5, "layer": 1,
                          "confidence": 0.96, "certainty_tier": "ironclad", "parent_nodes": [i]})
        for i in range(10):
            hints.append({"x": 480 + i * 40, "y": 440, "kind": i % 5, "layer": 2,
                          "confidence": 0.96, "certainty_tier": "ironclad", "parent_nodes": [10 + i]})
        move = solver.solve_endgame(cards, Counter(), hints=hints)
        self.assertIsNotNone(move)
        self.assertEqual(move["strategy"], "endgame_exact")
        self.assertEqual(move["unlock"]["triples_cleared"], 10)

    def test_cvar_search_fights_to_end_and_surfaces_prop_alert(self):
        # Tight 5/7 tray with 2 pairs + 1 singleton where taking a new singleton dies in most worlds,
        # but one card has legal next continuation on at least some sampled worlds.
        cards = [
            {"x": 500, "y": 400, "kind": 4, "stack_depth": 3.0, "blind_pile_len": 2},
            {"x": 580, "y": 400, "kind": 5, "stack_depth": 0.0, "blind_pile_len": 0},
        ]
        # World where card 0 exposes kind 0 (completing tray pair!), while in other worlds it exposes dead kind 9.
        worlds = []
        for w in range(8):
            exposed_kind = 0 if w == 0 else 9
            worlds.append([
                [4, 0.2, 3.0, 0, 2, 0],
                [5, 0.0, 0.0, 0, 0, 1],
                [exposed_kind, 0.2, 1.0, 1, 0, -1],
            ])
        tray = Counter({0: 2, 1: 2, 2: 1})
        res = long_search.search(cards, tray, samples=worlds, deep=False, fight_to_end=True, prop_alert_threshold=0.25)
        self.assertIsNotNone(res["move"])
        self.assertEqual(res["move"]["card"]["kind"], 4)
        self.assertIn("cvar25", res["move"])
        self.assertTrue(res["prop_alert"]["triggered"])

    def test_mine_recorded_samples_reads_flight_recorder_directory(self):
        with TemporaryDirectory() as tmp:
            rec = Path(tmp) / "session-20261208-220000-abcd"
            steps = rec / "steps"
            steps.mkdir(parents=True)
            (rec / "meta.json").write_text(json.dumps({"boardCleared": False, "steps": 1}), encoding="utf-8")
            step_payload = {
                "step": 0,
                "analysis": {
                    "tray": 4,
                    "visible": 2,
                    "hints": [],
                    "blind_piles": [],
                    "move": {"card": {"x": 500, "y": 400, "kind": 1}},
                    "rankings": [
                        {"index": 0, "card": {"x": 500, "y": 400, "kind": 1, "cover": 0.2, "stack_depth": 2.0, "blind_pile_len": 0},
                         "after_slots": 2, "score": 0.65, "long_search": {"composite": 0.68}},
                        {"index": 1, "card": {"x": 580, "y": 400, "kind": 2, "cover": 0.0, "stack_depth": 0.0, "blind_pile_len": 0},
                         "after_slots": 5, "score": 0.25, "long_search": {"composite": 0.22}},
                    ],
                },
            }
            (steps / "step-000.json").write_text(json.dumps(step_payload), encoding="utf-8")
            mined = replay_arena.mine_recorded_samples(tmp)
            self.assertEqual(len(mined), 1)
            self.assertEqual(len(mined[0]), 7)
            self.assertEqual(mined[0][3], 0)


if __name__ == "__main__":
    unittest.main()
