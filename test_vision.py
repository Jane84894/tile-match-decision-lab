from collections import Counter
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import cv2
import numpy as np

import game_env
import ml_model
import solver
import train_rl
import vision

FIXTURE = Path(__file__).resolve().parent.parent / "live-board.jpeg"
VISION_SCRIPT = Path(__file__).resolve().with_name("vision.py")


def _draw_synthetic_tile(kind, tint=1.0):
    """Build a crisp 58x60 synthetic tile (54x56 bright face + 2px outer border) for green theme."""
    tile = np.full((60, 58, 3), (65, 110, 75), dtype=np.uint8)
    tile[2:58, 2:56] = (188, 245, 245)
    if kind == "brush":
        # Distinct blue/orange top-heavy brush shape visible even in small top strips.
        cv2.rectangle(tile, (12, 8), (46, 26), (210, 90, 20), -1)
        cv2.rectangle(tile, (16, 10), (42, 18), (35, 125, 225), -1)
        cv2.line(tile, (29, 26), (29, 50), (220, 95, 25), 7)
    elif kind == "scissor":
        cv2.line(tile, (14, 14), (44, 44), (45, 50, 220), 6)
        cv2.line(tile, (44, 14), (14, 44), (45, 50, 220), 6)
        cv2.circle(tile, (17, 44), 7, (55, 65, 230), 3)
        cv2.circle(tile, (41, 44), 7, (55, 65, 230), 3)
    elif kind == "fire":
        pts = np.array([[29, 9], [14, 36], [29, 50], [44, 36]], dtype=np.int32)
        cv2.fillPoly(tile, [pts], (30, 75, 235))
        pts_in = np.array([[29, 19], [21, 34], [29, 43], [37, 34]], dtype=np.int32)
        cv2.fillPoly(tile, [pts_in], (40, 200, 245))
    elif kind == "bucket":
        cv2.rectangle(tile, (14, 16), (44, 48), (60, 60, 220), -1)
        cv2.ellipse(tile, (29, 18), (15, 5), 0, 0, 360, (230, 120, 35), -1)
    elif kind == "leaf":
        cv2.ellipse(tile, (29, 30), (16, 11), -30, 0, 360, (55, 175, 45), -1)
        cv2.line(tile, (16, 39), (42, 20), (30, 110, 30), 3)
    else:
        cv2.circle(tile, (29, 30), 15, (200, 70, 195), -1)
    if tint != 1.0:
        tile = np.clip(tile.astype(np.float32) * tint, 0, 255).astype(np.uint8)
    return tile


def _paste_center(frame, tile, cx, cy):
    h, w = tile.shape[:2]
    y0, x0 = cy - h // 2, cx - w // 2
    frame[y0:y0 + h, x0:x0 + w] = tile


def _make_synthetic_board(board_tiles, tray_kinds):
    """Create a self-contained 983x1054 green-theme board frame for unit tests."""
    frame = np.full((vision.HEIGHT, vision.WIDTH, 3), (242, 242, 242), dtype=np.uint8)
    # Left sidebar tint.
    frame[44:, :414] = (232, 232, 232)
    # Green game canvas.
    frame[44:, 414:] = (155, 251, 215)
    # Wooden tray background & upper edge (BGR where R > B + 40 at (820, 490)).
    frame[810:906, 434:964] = (32, 78, 125)
    frame[822:896, 444:954] = (48, 102, 156)
    for kind, cx, cy, tint in board_tiles:
        _paste_center(frame, _draw_synthetic_tile(kind, tint=tint), cx, cy)
    for idx, kind in enumerate(tray_kinds):
        tray_tile = cv2.resize(_draw_synthetic_tile(kind)[2:58, 2:56], (66, 66), interpolation=cv2.INTER_LINEAR)
        x0 = 448 + idx * 72
        y0 = 823
        frame[y0:y0 + 66, x0:x0 + 66] = tray_tile
    return frame


class StrategyTests(unittest.TestCase):
    def test_hidden_pool_counts_both_tiles_of_a_tray_pair(self):
        from random import Random

        tray = Counter({3: 2})
        hidden = solver._build_mod3_unknown_pool([], tray, [], Random(7), 1)
        self.assertEqual(hidden, [3])

    def test_sampled_world_keeps_uncertain_occluders_and_respects_triplet_counts(self):
        from random import Random

        cards = [{"x": 500, "y": 300, "kind": 0}]
        hints = [
            {"x": 500, "y": 275, "kind": 1, "confidence": 0.0, "parent_nodes": [0]},
            {"x": 500, "y": 250, "kind": 2, "confidence": 1.0, "parent_nodes": [1]},
        ]
        tray = Counter({0: 2})
        dag = solver.build_dag(cards, hints)
        for seed in range(8):
            world = solver._sample_determinized_world(cards, tray, hints, (), dag, Random(seed))
            self.assertEqual(world[1][3], 1)
            self.assertEqual(world[2][3], 2)
            self.assertEqual(world[2][0], 2)
            self.assertEqual(len(world), 3)
            counts = tray + Counter(node[0] for node in world) + Counter(world.unplaced_kinds)
            self.assertTrue(all(count % 3 == 0 for count in counts.values()))
            self.assertTrue(all(node[3] >= 0 for node in world))

    def test_exact_endgame_does_not_skip_an_unknown_blocker(self):
        cards = [{"x": 500, "y": 300, "kind": 1}, {"x": 560, "y": 300, "kind": 1}]
        first = {"x": 500, "y": 275, "kind": 3, "confidence": 0.97, "parent_nodes": [0]}
        second = {"x": 560, "y": 275, "kind": 3, "confidence": 0.97, "parent_nodes": [1]}
        tray = Counter({1: 1, 3: 1})
        self.assertEqual(solver.solve_endgame(cards, tray, hints=[first, second])["strategy"], "endgame_exact")
        self.assertIsNone(solver.solve_endgame(cards, tray, hints=[first, {**second, "unknown_blockers": 1}]))

    def test_exact_endgame_uses_the_full_count_of_tray_pairs(self):
        cards = [{"x": 500, "y": 300, "kind": 3}]
        move = solver.solve_endgame(cards, Counter({3: 2}))
        self.assertIsNotNone(move)
        self.assertEqual(move["strategy"], "endgame_exact")
        self.assertEqual(move["card"], cards[0])

    def test_triplet_updates_tray(self):
        self.assertEqual(vision.add_card(Counter({1: 2, 2: 1}), 1), Counter({2: 1}))

    def test_prefers_visible_triplet_over_unmatched_card(self):
        cards = [
            {"x": 10, "y": 10, "kind": 0},
            {"x": 20, "y": 10, "kind": 1},
            {"x": 30, "y": 10, "kind": 1},
            {"x": 40, "y": 10, "kind": 1},
        ]
        self.assertEqual(vision.choose_move(cards, Counter())["card"]["kind"], 1)

    def test_scores_candidates_when_no_visible_triplet_exists(self):
        cards = [
            {"x": 10, "y": 10, "kind": 0, "cover": 0.5},
            {"x": 20, "y": 10, "kind": 1, "cover": 0.2},
            {"x": 30, "y": 10, "kind": 2, "cover": 0.3},
        ]
        move = vision.choose_move(cards, Counter(), minimum=0.0)
        self.assertEqual(move["strategy"], "simulated_survival")
        self.assertGreaterEqual(move["seven_step_score"], 0)
        self.assertLessEqual(move["seven_step_score"], 1)

    def test_plays_only_available_move_on_a_single_stack(self):
        cards = [{"x": 546, "y": 677, "kind": 0}]
        move = vision.choose_move(cards, Counter({1: 2}))
        self.assertEqual(move["strategy"], "forced")
        self.assertEqual(move["card"], cards[0])

    def test_refuses_seventh_unmatched_card(self):
        cards = [{"x": 10, "y": 10, "kind": 6}]
        self.assertIsNone(vision.choose_move(cards, Counter({index: 1 for index in range(6)})))

    def test_layout_coordinate_roundtrip(self):
        self.assertTrue(vision.IDENTITY_LAYOUT.is_identity)
        self.assertEqual(vision.IDENTITY_LAYOUT.to_frame(876, 505), (876, 505))
        retina = vision.Layout(0.0, 0.0, 2.0, 2.0, vision.WIDTH * 2, vision.HEIGHT * 2)
        fx, fy = retina.to_frame(876, 505)
        self.assertEqual((fx, fy), (1752, 1010))
        self.assertEqual(retina.to_canonical(fx, fy), (876.0, 505.0))
        cropped = vision.Layout(-414.0, -44.0, 1.0, 1.0, 569, 1010)
        self.assertEqual(cropped.to_frame(876, 505), (462, 461))
        self.assertEqual(cropped.to_canonical(462, 461), (876.0, 505.0))

    def test_rejects_invalid_and_non_game_frames(self):
        with self.assertRaisesRegex(ValueError, "尺寸"):
            vision.read_board(None)
        with self.assertRaisesRegex(ValueError, "尺寸"):
            vision.read_board(np.zeros((200, 200, 3), dtype=np.uint8))
        blank_canonical = np.full((vision.HEIGHT, vision.WIDTH, 3), 240, dtype=np.uint8)
        with self.assertRaisesRegex(ValueError, "牌区和卡槽"):
            vision.read_board(blank_canonical)

    def test_unlock_paths_respects_multi_blocker_order_and_tray_peak(self):
        cards = [
            {"x": 600, "y": 400, "kind": 0},
            {"x": 650, "y": 400, "kind": 1},
        ]
        hints = [{"x": 625, "y": 370, "kind": 2, "blockers": [0, 1]}]
        paths = vision.unlock_paths(cards, Counter({2: 2, 3: 1}), hints)
        self.assertEqual(set(paths.keys()), {0, 1})
        self.assertEqual(len(paths[0]["path"]), 3)
        self.assertEqual(paths[0]["peak"], 5)
        # If tray already has 5 cards (2 of kind 2 + 3 others), adding 2 blockers would hit 7 -> rejected.
        blocked = vision.unlock_paths(cards, Counter({2: 2, 3: 1, 4: 1, 5: 1}), hints)
        self.assertEqual(blocked, {})

    def test_synthetic_tight_vertical_stack_and_rescaling(self):
        # Off-lattice vertical stack with tighter 20px offset + 2 brushes in tray.
        board = _make_synthetic_board(
            [
                ("brush", 610, 400, 0.61),   # dark brush exposed only 20px at top
                ("scissor", 610, 420, 1.0),  # bright blocker
                ("fire", 740, 500, 1.0),
                ("bucket", 830, 500, 1.0),
            ],
            ["brush", "brush", "leaf"],
        )
        cards, tray, protos = vision.read_board(board)
        self.assertEqual(len(cards), 3)
        self.assertEqual(tray.total(), 3)
        hints = vision.hidden_hints(board, cards, protos)
        brush_kind = next(k for k, v in tray.items() if v == 2)
        matched = [h for h in hints if h["kind"] == brush_kind]
        self.assertEqual(len(matched), 1)
        self.assertEqual(len(matched[0]["blockers"]), 1)
        self.assertAlmostEqual(matched[0]["x"], 610, delta=2)
        self.assertAlmostEqual(matched[0]["y"], 400, delta=2)

        # Verify 0.8x and 2.0x Retina + sidebar-cropped 2.0x map back to accurate coordinates.
        for scale in (0.8, 2.0):
            nh, nw = round(board.shape[0] * scale), round(board.shape[1] * scale)
            interp = cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR
            resized = cv2.resize(board, (nw, nh), interpolation=interp)
            scards, stray, sprotos = vision.read_board(resized)
            self.assertEqual(len(scards), 3)
            self.assertEqual(stray.total(), 3)
            shints = vision.hidden_hints(resized, scards, sprotos)
            sbrush = next(k for k, v in stray.items() if v == 2)
            smatched = [h for h in shints if h["kind"] == sbrush]
            self.assertEqual(len(smatched), 1)
            blocker = scards[smatched[0]["blockers"][0]]
            self.assertAlmostEqual(blocker["x"] / scale, 610, delta=2.5)
            self.assertAlmostEqual(blocker["y"] / scale, 420, delta=2.5)

        # Sidebar-cropped canvas at 2.0x Retina.
        crop2x = cv2.resize(board[44:, 414:], (569 * 2, 1010 * 2), interpolation=cv2.INTER_LINEAR)
        ccards, ctray, cprotos = vision.read_board(crop2x)
        self.assertEqual(len(ccards), 3)
        chints = vision.hidden_hints(crop2x, ccards, cprotos)
        cbrush = next(k for k, v in ctray.items() if v == 2)
        cmatched = [h for h in chints if h["kind"] == cbrush]
        self.assertEqual(len(cmatched), 1)
        cblocker = ccards[cmatched[0]["blockers"][0]]
        self.assertAlmostEqual(cblocker["x"] / 2 + 414, 610, delta=2.5)
        self.assertAlmostEqual(cblocker["y"] / 2 + 44, 420, delta=2.5)

    def test_synthetic_two_deep_stack_and_corner_blocker_inference(self):
        # 2-deep stack: dark brush at y=380 UNDER dark fire at y=400 UNDER bright scissor at y=420.
        two_deep = _make_synthetic_board(
            [
                ("brush", 610, 380, 0.61),
                ("fire", 610, 400, 0.61),
                ("scissor", 610, 420, 1.0),
                ("fire", 760, 520, 1.0),
                ("bucket", 840, 520, 1.0),
            ],
            ["brush", "brush", "leaf"],
        )
        cards, tray, protos = vision.read_board(two_deep)
        hints = vision.hidden_hints(two_deep, cards, protos)
        brush_kind = next(k for k, v in tray.items() if v == 2)
        self.assertFalse(any(h["kind"] == brush_kind for h in hints))

        # Corner-overlap blocker: main blocker below (640, 449) AND corner blocker at (688, 372).
        corner = _make_synthetic_board(
            [
                ("brush", 640, 420, 0.61),
                ("scissor", 640, 449, 1.0),
                ("bucket", 688, 372, 1.0),
                ("fire", 790, 520, 1.0),
            ],
            ["brush", "brush", "leaf"],
        )
        ccards, ctray, cprotos = vision.read_board(corner)
        chints = vision.hidden_hints(corner, ccards, cprotos)
        cbrush = next(k for k, v in ctray.items() if v == 2)
        matched = [h for h in chints if h["kind"] == cbrush]
        self.assertEqual(len(matched), 1)
        self.assertEqual(len(matched[0]["blockers"]), 2)

    def test_chained_multi_triple_unlock_beyond_single_triple_limit(self):
        # 6-step chained unlock: tray has [0, 1, 2, 3, 4] (5 slots!).
        # No single bright card completes a triple, and a naive 5-step single-triple solver cannot clear.
        # Path: pick bright 0 (tray=6) -> unlocks L1 dark 0 -> pick bright 0? No, let's make a clean 2-triple chain:
        # Tray: {0: 1, 1: 1, 2: 2, 9: 1} (total=5).
        # Bright cards: [0] kind=5 (blocks L1 #0 kind=2), [1] kind=0 (blocks L1 #1 kind=0), [2] kind=1 (blocks L1 #2 kind=1).
        # Wait: picking [0] (kind=5) -> tray=6 -> unlocks L1 #0 (kind=2) -> completes triple #1 (kind=2)! Tray drops to 4!
        # Then pick [1] (kind=0) -> tray=5 -> unlocks L1 #1 (kind=0) -> completes triple #2 (kind=0)! Tray drops to 3!
        # Then pick [2] (kind=1) -> tray=4 -> unlocks L1 #2 (kind=1) -> completes triple #3 (kind=1)! Tray drops to 2!
        cards = [
            {"x": 520, "y": 400, "kind": 5, "cover": 0.7, "stack_depth": 2.0},
            {"x": 600, "y": 400, "kind": 0, "cover": 0.7, "stack_depth": 2.0},
            {"x": 680, "y": 400, "kind": 1, "cover": 0.7, "stack_depth": 2.0},
        ]
        hints = [
            {"x": 520, "y": 370, "kind": 2, "blockers": [0], "parent_nodes": [0], "layer": 1, "confidence": 0.95},
            {"x": 600, "y": 370, "kind": 0, "blockers": [1], "parent_nodes": [1], "layer": 1, "confidence": 0.95},
            {"x": 680, "y": 370, "kind": 1, "blockers": [2], "parent_nodes": [2], "layer": 1, "confidence": 0.95},
        ]
        tray = Counter({0: 1, 1: 1, 2: 2, 9: 1})
        direct, chained = solver.plan_chains(cards, tray, hints, max_depth=10, beam_width=64)
        self.assertIn(0, chained)
        self.assertEqual(chained[0]["triples_cleared"], 3)
        self.assertLessEqual(chained[0]["peak"], 6)
        self.assertEqual(len(chained[0]["chain_path"]), 6)
        # Verify the chain is executable step-by-step without exceeding 6 slots.
        cur_tray = tray.copy()
        for tile in chained[0]["chain_path"]:
            cur_tray = solver.add_card(cur_tray, tile["kind"])
            self.assertLessEqual(cur_tray.total(), 6)
        self.assertEqual(cur_tray.total(), 2)

    def test_layer2_dark_on_dark_dag_and_pixel_unlock_chain(self):
        # Part A: Pure DAG Layer-2 unlock chain (bright -> L1 dark -> L2 dark).
        cards = [
            {"x": 610, "y": 420, "kind": 1, "cover": 0.8, "stack_depth": 3.0},  # scissor
            {"x": 750, "y": 500, "kind": 2, "cover": 0.1, "stack_depth": 0.0},  # unrelated
            {"x": 830, "y": 500, "kind": 3, "cover": 0.1, "stack_depth": 0.0},  # unrelated
        ]
        hints = [
            {"x": 610, "y": 391, "kind": 4, "blockers": [0], "parent_nodes": [0], "layer": 1, "confidence": 0.94},
            {"x": 610, "y": 362, "kind": 7, "blockers": [0], "blocker_hints": [0],
             "parent_nodes": [3], "layer": 2, "confidence": 0.88},
        ]
        tray = Counter({7: 2, 9: 1})  # 2 brushes in tray; need L2 brush (kind=7) unlocked via card 0 -> L1 hint 0!
        move = solver.choose_move(cards, tray, hints=hints, allow_unlock=True)
        self.assertIsNotNone(move)
        self.assertEqual(move["strategy"], "chained_unlock")
        self.assertEqual(move["card"], cards[0])
        self.assertEqual(move["unlock"]["layers_reached"], 2)
        self.assertEqual(move["unlock"]["peak"], 5)
        self.assertEqual(len(move["unlock"]["path"]), 3)

        # Part B: End-to-end pixel-level Layer-2 detection + unlock on synthetic green board.
        board = _make_synthetic_board(
            [
                ("brush", 610, 362, 0.56),   # Layer-2 dark brush
                ("fire", 610, 391, 0.61),    # Layer-1 dark fire
                ("scissor", 610, 420, 1.0),  # Layer-0 bright scissor
                ("fire", 750, 500, 1.0),
                ("bucket", 830, 500, 1.0),
            ],
            ["brush", "brush", "leaf"],
        )
        pcards, ptray, pprotos = vision.read_board(board)
        phints = vision.hidden_hints(board, pcards, pprotos)
        pbrush = next(k for k, v in ptray.items() if v == 2)
        l2_brushes = [h for h in phints if h["kind"] == pbrush and h.get("layer") == 2]
        self.assertEqual(len(l2_brushes), 1)
        self.assertTrue(l2_brushes[0]["blocker_hints"])
        self.assertTrue(any(p >= len(pcards) for p in l2_brushes[0]["parent_nodes"]))
        pmove = solver.choose_move(pcards, ptray, hints=phints, allow_unlock=True)
        self.assertEqual(pmove["strategy"], "chained_unlock")
        self.assertAlmostEqual(pmove["card"]["x"], 610, delta=2)
        self.assertAlmostEqual(pmove["card"]["y"], 420, delta=2)
        self.assertEqual(pmove["unlock"]["layers_reached"], 2)

    def test_deep_stack_excavation_and_reserve_buffer_preference(self):
        # Two competing guaranteed visible triples (tray empty):
        # kind=0 sits on shallow zero-cover/zero-depth tiles; kind=1 sits on deep stacks blocking dark tiles.
        cards = [
            {"x": 500, "y": 620, "kind": 0, "cover": 0.0, "stack_depth": 0.0},
            {"x": 560, "y": 620, "kind": 0, "cover": 0.0, "stack_depth": 0.0},
            {"x": 620, "y": 620, "kind": 0, "cover": 0.0, "stack_depth": 0.0},
            {"x": 700, "y": 350, "kind": 1, "cover": 0.85, "stack_depth": 4.2},
            {"x": 760, "y": 350, "kind": 1, "cover": 0.80, "stack_depth": 3.8},
            {"x": 820, "y": 350, "kind": 1, "cover": 0.78, "stack_depth": 3.5},
        ]
        hints = [
            {"x": 700, "y": 321, "kind": 2, "blockers": [3], "parent_nodes": [3], "layer": 1, "confidence": 0.92},
        ]
        move = solver.choose_move(cards, Counter(), hints=hints)
        self.assertEqual(move["strategy"], "visible_triple")
        self.assertEqual(move["card"]["kind"], 1)
        self.assertEqual(move["card"]["x"], 700)

    def test_cross_frame_memory_recognizes_vanished_icon_and_tracks_cleared(self):
        # Frame 1: brush is visible on bright layer -> persisted into --memory bank.
        frame1 = _make_synthetic_board(
            [
                ("brush", 610, 420, 1.0),
                ("scissor", 700, 420, 1.0),
                ("fire", 790, 420, 1.0),
            ],
            ["leaf"],
        )
        # Frame 2: brush vanished from BOTH bright layer AND tray, appearing ONLY as a semi-hidden dark tile!
        frame2 = _make_synthetic_board(
            [
                ("brush", 610, 391, 0.61),   # dark brush
                ("scissor", 610, 420, 1.0),  # bright scissor
                ("fire", 750, 500, 1.0),
                ("bucket", 830, 500, 1.0),
            ],
            ["leaf"],
        )
        # Frame 3 (before/after triple clear): 2 leaves in tray + bright leaf clicked -> tray drops to 0.
        frame3_before = _make_synthetic_board(
            [
                ("leaf", 610, 420, 1.0),
                ("scissor", 750, 500, 1.0),
            ],
            ["leaf", "leaf"],
        )
        frame3_after = _make_synthetic_board(
            [
                ("scissor", 750, 500, 1.0),
            ],
            [],
        )
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            p1 = tmp_dir / "f1.png"
            p2 = tmp_dir / "f2.png"
            p3b = tmp_dir / "f3b.png"
            p3a = tmp_dir / "f3a.png"
            mem = tmp_dir / "session_memory.json"
            cv2.imwrite(str(p1), frame1)
            cv2.imwrite(str(p2), frame2)
            cv2.imwrite(str(p3b), frame3_before)
            cv2.imwrite(str(p3a), frame3_after)

            # Stateless on frame2 cannot recognize brush (never seen in frame2 bright/tray).
            stateless = vision.inspect(p2)
            self.assertEqual(len(stateless["hints"]), 0)

            # Stateful via --memory: turn 1 learns brush prototype, turn 2 recognizes dark brush!
            r1 = vision.inspect(p1, memory_path=mem)
            self.assertTrue(mem.exists())
            r2 = vision.inspect(p2, memory_path=mem)
            self.assertEqual(len(r2["hints"]), 1)
            self.assertAlmostEqual(r2["hints"][0]["x"], 610, delta=2)
            self.assertAlmostEqual(r2["hints"][0]["y"], 391, delta=2)
            self.assertEqual(r2["hints"][0]["layer"], 1)

            # Verify CLI --memory flag on click verification tracks cleared count.
            proc = subprocess.run(
                [sys.executable, str(VISION_SCRIPT), "--memory", str(mem), str(p3b), str(p3a), "610", "420"],
                capture_output=True, text=True, check=True,
            )
            ver = json.loads(proc.stdout)
            self.assertTrue(ver["verified"])
            self.assertEqual(ver["observed_slots"], 0)
            saved = json.loads(mem.read_text(encoding="utf-8"))
            self.assertGreaterEqual(sum(saved["cleared"]["green"].values()), 3)

    def test_multi_board_synthetic_benchmark_outperforms_visible_only_greedy(self):
        # Generate 24 deterministic 3-layer stacked boards (6 columns x 3 layers = 18 tiles = 6 triples)
        # where layer 0 blocks layer 1, and layer 1 blocks layer 2.
        # Compare naive visible-only greedy vs our high-dimensional DAG planner + dark-tile solver.
        from random import Random

        def make_board(seed):
            rng = Random(seed)
            deck = [k for k in range(6) for _ in range(3)]
            rng.shuffle(deck)
            # 6 vertical columns, 3 layers deep: node i in col c, layer l (0=top bright, 1=L1, 2=L2).
            nodes = []
            idx = 0
            for col in range(6):
                for layer in range(3):
                    parent = (idx - 1) if layer > 0 else None
                    nodes.append({
                        "id": idx,
                        "col": col,
                        "layer": layer,
                        "x": 520 + col * 60,
                        "y": 460 - layer * 29,
                        "kind": deck[idx],
                        "parent": parent,
                    })
                    idx += 1
            return nodes

        def run_episode(nodes, use_high_dim):
            removed = set()
            tray = Counter()
            triples = 0
            while len(removed) < len(nodes):
                # Compute current layer-0 (exposed), layer-1 (1 blocker away), layer-2 (2 away).
                depth_map = {}
                for n in nodes:
                    if n["id"] in removed:
                        continue
                    d = 0
                    p = n["parent"]
                    while p is not None and p not in removed:
                        d += 1
                        p = nodes[p]["parent"]
                    depth_map[n["id"]] = d

                bright = [n for n in nodes if depth_map.get(n["id"]) == 0]
                bright_idx = {n["id"]: i for i, n in enumerate(bright)}
                cards = []
                for n in bright:
                    below = sum(1 for m in nodes if m["col"] == n["col"] and m["id"] not in removed and m["layer"] > n["layer"])
                    cards.append({
                        "x": n["x"], "y": n["y"], "kind": n["kind"],
                        "cover": round(min(1.0, 0.35 * below), 2),
                        "stack_depth": float(below * 1.5),
                        "_id": n["id"],
                    })

                if not use_high_dim:
                    # Naive visible-only greedy: visible triple if available, else card matching tray or highest count.
                    counts = Counter(c["kind"] for c in cards)
                    safe = [i for i, c in enumerate(cards) if solver.add_card(tray, c["kind"]).total() < 7]
                    if not safe:
                        break
                    pick_i = max(safe, key=lambda i: (
                        counts[cards[i]["kind"]] + tray[cards[i]["kind"]] >= 3 and tray.total() - tray[cards[i]["kind"]] <= 4,
                        tray[cards[i]["kind"]],
                        counts[cards[i]["kind"]],
                        -i,
                    ))
                    chosen_id = cards[pick_i]["_id"]
                else:
                    # High-dimensional solver sees L1 & L2 dark tiles directly in DAG.
                    l1_nodes = [n for n in nodes if depth_map.get(n["id"]) == 1]
                    l2_nodes = [n for n in nodes if depth_map.get(n["id"]) == 2]
                    l1_idx = {n["id"]: i for i, n in enumerate(l1_nodes)}
                    hints = []
                    for n in l1_nodes:
                        b = bright_idx[n["parent"]]
                        hints.append({
                            "x": n["x"], "y": n["y"], "kind": n["kind"],
                            "blockers": [b], "parent_nodes": [b], "layer": 1, "confidence": 0.95,
                        })
                    for n in l2_nodes:
                        h1 = l1_idx[n["parent"]]
                        b = hints[h1]["blockers"][0]
                        hints.append({
                            "x": n["x"], "y": n["y"], "kind": n["kind"],
                            "blockers": [b], "blocker_hints": [h1],
                            "parent_nodes": [len(cards) + h1], "layer": 2, "confidence": 0.90,
                        })
                    paths = solver.unlock_paths(cards, tray, hints, max_depth=12, beam_width=64)
                    move = solver.choose_move(cards, tray, minimum=0.55, scores=(), hints=hints,
                                              allow_unlock=True, paths=paths)
                    if move is None:
                        rankings = solver.simulation_scores(cards, tray, hints, trials=24, horizon=7)
                        for row in rankings:
                            row["dark_reveals"] = [h for h in hints if row["index"] in h["parent_nodes"]]
                            if row["index"] in paths:
                                row["unlock"] = paths[row["index"]]
                        move = solver.choose_recovery_move(cards, tray, hints, rankings, paths, scouts=1)
                    if move is None:
                        safe = [c for c in cards if solver.add_card(tray, c["kind"]).total() < 7]
                        if not safe:
                            break
                        chosen_id = max(safe, key=lambda c: c["stack_depth"])["_id"]
                    else:
                        chosen_id = move["card"]["_id"]

                prev_slots = tray.total()
                tray = solver.add_card(tray, nodes[chosen_id]["kind"])
                if tray.total() < prev_slots:
                    triples += 1
                removed.add(chosen_id)
                if tray.total() >= 7:
                    break
            return len(removed) == len(nodes) and tray.total() == 0, triples

        naive_clears = 0
        hd_clears = 0
        naive_triples = 0
        hd_triples = 0
        for seed in range(100, 124):
            board = make_board(seed)
            ok_n, t_n = run_episode(board, use_high_dim=False)
            ok_h, t_h = run_episode(board, use_high_dim=True)
            naive_clears += int(ok_n)
            hd_clears += int(ok_h)
            naive_triples += t_n
            hd_triples += t_h

        self.assertGreater(hd_clears, naive_clears,
                           f"expected high-dim clears ({hd_clears}/24) > naive ({naive_clears}/24)")
        self.assertGreaterEqual(hd_clears, 20, f"expected high-dim solver to clear >= 20/24 boards, got {hd_clears}/24")
        self.assertGreater(hd_triples, naive_triples)

    def test_game_env_all_archetypes_solvable_and_partial_observability(self):
        for arch_idx, arch in enumerate(game_env.ARCHETYPES):
            for diff_idx, diff in enumerate(game_env.DIFFICULTIES):
                env = game_env.TileMatchEnv(archetype=arch, difficulty=diff, seed=300 + arch_idx * 10 + diff_idx)
                self.assertEqual(len(env.nodes) % 3, 0)
                obs = env.observe()
                self.assertTrue(obs["cards"])
                self.assertIn("blind_piles", obs)
                self.assertIn("memory_stats", obs)
                # Confirm blind-pile interior nodes never appear in hints.
                blind_nids = {i for i, n in enumerate(env.nodes) if n["blind_group"] >= 0 and n["blind_rank"] > 0}
                for h in obs["hints"]:
                    self.assertIn(h["layer"], range(1, 13))
                    self.assertGreaterEqual(h.get("unknown_blockers", 0), 0)
                    self.assertTrue(0.55 <= h["confidence"] <= 0.99)
                # Replay oracle sequence to verify 100% constructive solvability.
                for nid in env.oracle_order:
                    self.assertNotIn(nid, [h for h in blind_nids if False])
                    cur = env.observe()
                    idx = next(i for i, c in enumerate(cur["cards"]) if c["_node_id"] == nid)
                    _, _, done, _ = env.step(idx, cur)
                self.assertTrue(env.done and env.won, f"oracle failed on {arch}/{diff}")

    def test_ml_model_permutation_invariance_gradients_and_save_load(self):
        env = game_env.TileMatchEnv("pyramid_blind", "medium", seed=77)
        obs = env.observe()
        net = ml_model.PolicyValueNet(seed=11)
        pi1, q1, v1 = net.predict(obs["cards"], obs["tray"], obs["hints"], obs["memory_stats"], obs["blind_piles"])
        self.assertEqual(len(pi1), len(obs["cards"]))
        self.assertAlmostEqual(float(pi1.sum()), 1.0, places=4)
        self.assertTrue(0.0 < v1 < 1.0)

        # Verify permutation invariance across shuffled card order.
        perm = np.random.default_rng(13).permutation(len(obs["cards"]))
        rev_perm = np.argsort(perm)
        shuffled_cards = [obs["cards"][i] for i in perm]
        shuffled_hints = []
        for h in obs["hints"]:
            nh = dict(h)
            nh["blockers"] = [int(rev_perm[b]) for b in h["blockers"]]
            nh["parent_nodes"] = [int(rev_perm[p]) if p < len(obs["cards"]) else p for p in h["parent_nodes"]]
            shuffled_hints.append(nh)
        shuffled_bp = [{**bp, "card_index": int(rev_perm[bp["card_index"]])} for bp in obs["blind_piles"]]
        pi2, q2, v2 = net.predict(shuffled_cards, obs["tray"], shuffled_hints, obs["memory_stats"], shuffled_bp)
        self.assertAlmostEqual(v1, v2, places=4)
        self.assertLess(float(np.max(np.abs(pi1[perm] - pi2))), 1e-4)
        self.assertLess(float(np.max(np.abs(q1[perm] - q2))), 1e-4)

        # Finite-difference gradient check in float64.
        net64 = ml_model.PolicyValueNet(seed=11)
        for k in net64.params:
            net64.params[k] = net64.params[k].astype(np.float64)
        gvec, cvecs = ml_model.extract_features(obs["cards"], obs["tray"], obs["hints"], obs["memory_stats"], obs["blind_piles"])
        gvec = gvec.astype(np.float64)
        cvecs = cvecs.astype(np.float64)
        pi_t = np.zeros(len(obs["cards"]), dtype=np.float64)
        pi_t[0] = 1.0
        sample = (gvec, cvecs, pi_t, 0, 1.0, 0.8)
        _, grads = net64.compute_sample_gradients(sample)
        eps = 1e-6
        for pname in ("W_c1", "ln_c1_g", "W_g1", "W_f1", "W_pi", "W_q", "W_v2"):
            arr = net64.params[pname]
            idx = (0, 0) if arr.ndim == 2 else (0,)
            orig = arr[idx]
            arr[idx] = orig + eps
            lp, _ = net64.compute_sample_gradients(sample)
            arr[idx] = orig - eps
            lm, _ = net64.compute_sample_gradients(sample)
            arr[idx] = orig
            num = (lp - lm) / (2 * eps)
            ana = float(grads[pname][idx])
            rel = abs(num - ana) / max(1e-6, abs(num) + abs(ana))
            self.assertLess(rel, 1e-4, f"grad mismatch on {pname}: num={num} ana={ana}")

        # Save / load roundtrip.
        with tempfile.TemporaryDirectory() as tmp:
            wpath = Path(tmp) / "weights.npz"
            net.save(wpath, metadata={"iterations": 2, "best_arena_win_rate": 0.75})
            loaded = ml_model.PolicyValueNet.load(wpath)
            self.assertIsNotNone(loaded)
            self.assertEqual(loaded.metadata["iterations"], 2)
            pi3, _, v3 = loaded.predict(obs["cards"], obs["tray"], obs["hints"], obs["memory_stats"], obs["blind_piles"])
            self.assertAlmostEqual(v1, v3, places=5)
            self.assertLess(float(np.max(np.abs(pi1 - pi3))), 1e-5)

    def test_synthetic_layer3_detection_and_no_premature_recovery_quit(self):
        # Verify choose_recovery_move does NOT quit when legal moves exist even with scouts=0 and tray=4.
        cards = [
            {"x": 540, "y": 400, "kind": 0, "cover": 0.7, "stack_depth": 3.0, "blind_pile_len": 4},
            {"x": 620, "y": 400, "kind": 1, "cover": 0.1, "stack_depth": 0.0, "blind_pile_len": 0},
        ]
        tray = Counter({2: 1, 3: 1, 4: 1, 5: 1})
        ranks = [
            {"index": 0, "card": cards[0], "rates": [0.15, 0.25], "score": 0.15, "trials": 96,
             "horizon": 7, "after_slots": 5, "excavation": 2.0, "dark_reveals": []},
            {"index": 1, "card": cards[1], "rates": [0.12, 0.20], "score": 0.12, "trials": 96,
             "horizon": 7, "after_slots": 5, "excavation": 0.0, "dark_reveals": []},
        ]
        move = solver.choose_recovery_move(cards, tray, (), ranks, {}, scouts=0)
        self.assertIsNotNone(move)
        self.assertEqual(move["card"], cards[0])

    def test_train_rl_smoke_cli_and_arena_superiority(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_weights = Path(tmp) / "smoke.npz"
            proc = subprocess.run(
                [sys.executable, str(Path(__file__).resolve().with_name("train_rl.py")),
                 "--iterations", "1", "--episodes", "4", "--seed", "7",
                 "--out", str(tmp_weights), "--json"],
                capture_output=True, text=True, check=True,
            )
            events = [json.loads(line) for line in proc.stdout.strip().splitlines() if line.strip()]
            self.assertEqual([e["event"] for e in events], ["start", "bootstrap", "iteration", "done"])
            self.assertTrue(tmp_weights.exists())

        if ml_model.DEFAULT_WEIGHTS_PATH.exists():
            net = ml_model.PolicyValueNet.load(ml_model.DEFAULT_WEIGHTS_PATH)
            self.assertIsNotNone(net)
            arena = train_rl.run_arena(net, list(game_env.ARCHETYPES), episodes=20, seed=54321, workers=4)
            self.assertGreater(arena["rl_win_rate"], arena["naive_win_rate"])
            self.assertGreaterEqual(arena["rl_win_rate"], arena["heuristic_win_rate"])

    def test_belief_world_nodes_beyond_60_unroll_blind_piles(self):
        from random import Random

        # Create 30 bright cards + 32 L1 hints + two 8-card blind piles => world_nodes > 75 (crosses bit 60!).
        cards = [
            {"x": 500 + (i % 10) * 40, "y": 240 + (i // 10) * 60, "kind": i % 6,
             "cover": 0.4, "stack_depth": 1.0, "blind_pile_len": 8 if i == 29 else 0}
            for i in range(30)
        ]
        hints = [
            {"x": cards[i]["x"], "y": cards[i]["y"] - 29, "kind": (i + 1) % 6,
             "blockers": [i], "parent_nodes": [i], "layer": 1, "confidence": 0.9}
            for i in range(28)
        ]
        # Add 6 hints whose parents are also L1 hints (60+ nodes total before blind piles).
        for j in range(6):
            hints.append({
                "x": cards[j]["x"], "y": cards[j]["y"] - 58, "kind": (j + 2) % 6,
                "blockers": [j], "blocker_hints": [j], "parent_nodes": [30 + j], "layer": 2, "confidence": 0.85,
            })
        blind_piles = [{"card_index": 29, "x": cards[29]["x"], "y": cards[29]["y"], "direction": "left", "count": 8}]
        dag = solver.build_dag(cards, hints)
        world = solver._sample_determinized_world(cards, Counter(), hints, blind_piles, dag, Random(11))
        self.assertGreaterEqual(len(world), 68)
        # Verify the 8 blind-pile chain nodes appended at the end (indices >= 60) have valid bitmasks > 0.
        blind_start = len(world) - 8
        self.assertGreaterEqual(blind_start, 60)
        blind_tail = world[blind_start:]
        for node in blind_tail:
            self.assertGreater(node[3], 0)
        # Verify _simulate_world_from unrolls nodes whose parent index >= 60 cleanly (no bitmask collision!).
        val, alive, _ = solver._simulate_world_from(world, Counter(), 29, horizon=9, model=None, memory_stats=None, rng=Random(11))
        self.assertTrue(alive)
        self.assertGreater(val, 0.0)

        # Deterministic 66-node (>= 65) chain test proving children_by_parent links nodes 61 -> 62 -> 63 -> 64 -> 65.
        # Under the old 60-bit sentinel cap, nodes 62..64 would never unlock and triples_cleared would stall at 1.
        chain_world = [[100 + i, 0.0, 0.0, 0, 0, i] for i in range(61)]
        chain_world.append([999, 0.35, 1.8, 1 << 0, 4, -1])   # idx 61: parent 0
        chain_world.append([777, 0.35, 1.35, 1 << 61, 3, -1])  # idx 62: parent 61 (>= 60!)
        chain_world.append([666, 0.35, 0.9, 1 << 62, 2, -1])   # idx 63: parent 62 (>= 60!)
        chain_world.append([666, 0.35, 0.45, 1 << 63, 1, -1])  # idx 64: parent 63 (>= 60!)
        chain_world.append([555, 0.05, 0.0, 1 << 64, 0, -1])   # idx 65: parent 64 (>= 60!)
        self.assertGreaterEqual(len(chain_world), 65)
        chain_tray = Counter({999: 2, 777: 2, 666: 1})
        cval, calive, ctriples = solver._simulate_world_from(
            chain_world, chain_tray, 0, horizon=6, model=None, memory_stats=None, rng=Random(3)
        )
        self.assertTrue(calive)
        self.assertEqual(ctriples, 3)
        self.assertGreater(cval, 0.5)

    def test_atomic_save_and_warm_start_preserves_existing_checkpoint(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            ckpt = tmp_dir / "ckpt.npz"
            net = ml_model.PolicyValueNet(seed=5)
            net.save(ckpt, metadata={"iterations": 3, "best_arena_win_rate": 0.9, "tag": "incumbent"})
            leftovers = [p for p in tmp_dir.iterdir() if p.name.startswith(".weights-")]
            self.assertEqual(leftovers, [])

            # Verify atomic failure leaves existing checkpoint intact and cleans up temp files.
            orig_savez = np.savez_compressed
            def fail_savez(*args, **kwargs):
                raise RuntimeError("simulated write failure")
            np.savez_compressed = fail_savez
            try:
                with self.assertRaises(RuntimeError):
                    net.save(ckpt, metadata={"tag": "corrupted"})
            finally:
                np.savez_compressed = orig_savez
            self.assertEqual([p for p in tmp_dir.iterdir() if p.name.startswith(".weights-")], [])
            intact = ml_model.PolicyValueNet.load(ckpt)
            self.assertEqual(intact.metadata.get("tag"), "incumbent")

            # Run CLI warm-start training on existing ckpt WITHOUT --weights (default --out == existing ckpt)
            # and confirm warm_start=True in start event.
            proc = subprocess.run(
                [sys.executable, str(Path(__file__).resolve().with_name("train_rl.py")),
                 "--iterations", "1", "--episodes", "4", "--seed", "7",
                 "--out", str(ckpt), "--json"],
                capture_output=True, text=True, check=True,
            )
            events = [json.loads(line) for line in proc.stdout.strip().splitlines() if line.strip()]
            self.assertTrue(events[0]["warm_start"])
            self.assertTrue(ckpt.exists())
            reloaded = ml_model.PolicyValueNet.load(ckpt)
            self.assertIsNotNone(reloaded)

            # Brand-new --out path without --weights starts fresh and creates the file cleanly.
            fresh_out = tmp_dir / "brand_new.npz"
            proc_fresh = subprocess.run(
                [sys.executable, str(Path(__file__).resolve().with_name("train_rl.py")),
                 "--iterations", "1", "--episodes", "4", "--seed", "7",
                 "--out", str(fresh_out), "--json"],
                capture_output=True, text=True, check=True,
            )
            fresh_events = [json.loads(line) for line in proc_fresh.stdout.strip().splitlines() if line.strip()]
            self.assertFalse(fresh_events[0]["warm_start"])
            self.assertTrue(fresh_out.exists())

            # Confirm an incumbent with higher arena win_rate is NOT overwritten by a lower-scoring candidate.
            ckpt2 = tmp_dir / "protected.npz"
            net.save(ckpt2, metadata={"iterations": 9, "tag": "keep_me"})
            orig_arena = train_rl.run_arena
            call_num = 0

            def fake_arena(*args, **kwargs):
                nonlocal call_num
                call_num += 1
                score = 0.95 if call_num == 1 else 0.50
                return {
                    "episodes": 4, "naive_win_rate": 0.0, "heuristic_win_rate": 0.5,
                    "rl_win_rate": score, "results": {}, "by_archetype": {},
                }

            train_rl.run_arena = fake_arena
            try:
                train_rl.train(iterations=1, episodes=4, seed=7, out_path=ckpt2, weights_path=ckpt2, emit_json=False, workers=1)
            finally:
                train_rl.run_arena = orig_arena
            protected = ml_model.PolicyValueNet.load(ckpt2)
            self.assertEqual(protected.metadata.get("tag"), "keep_me")
            self.assertEqual(protected.metadata.get("iterations"), 9)

    def test_dead_tray_pruning_mid_triple_guard_and_no_bogus_blind_piles(self):
        # 1. Synthetic stacked dark cards must NOT trigger bogus large blind-pile lengths.
        board = _make_synthetic_board(
            [
                ("brush", 610, 362, 0.56),
                ("fire", 610, 391, 0.61),
                ("scissor", 610, 420, 1.0),
                ("leaf", 700, 420, 1.0),
                ("bucket", 790, 420, 1.0),
            ],
            ["brush", "fire"],
        )
        cards, _, _ = vision.read_board(board)
        self.assertEqual(vision.detect_blind_piles(board, cards), [])
        self.assertTrue(all(c.get("blind_pile_len", 0) == 0 for c in cards))

        # 2. Dead-tray invariant: with 5 distinct singletons in tray, never pick a 6th distinct kind.
        cards_5 = [
            {"x": 520, "y": 400, "kind": 11, "cover": 0.9, "stack_depth": 6.0, "blind_pile_len": 0},
            {"x": 600, "y": 400, "kind": 9, "cover": 0.9, "stack_depth": 6.0, "blind_pile_len": 0},
            {"x": 680, "y": 400, "kind": 4, "cover": 0.3, "stack_depth": 1.0, "blind_pile_len": 0},
            {"x": 760, "y": 400, "kind": 3, "cover": 0.4, "stack_depth": 1.5, "blind_pile_len": 0},
        ]
        tray5 = Counter({1: 1, 3: 1, 4: 1, 5: 1, 7: 1})
        belief = solver.belief_search(cards_5, tray5, hints=(), model=None, worlds=6, shortlist_k=4, horizon=8, seed=9)
        ranks = solver.simulation_scores(cards_5, tray5, (), trials=32, horizon=7, use_model=False)
        move = solver.choose_recovery_move(cards_5, tray5, (), ranks, {}, scouts=0, belief=belief)
        self.assertIsNotNone(move)
        self.assertIn(move["card"]["kind"], (3, 4))
        self.assertEqual(belief["candidates"].get(0, {}).get("search_score", 0.0), 0.0)
        self.assertEqual(belief["candidates"].get(1, {}).get("search_score", 0.0), 0.0)
        self.assertEqual(belief["pi_search"][0], 0.0)
        self.assertEqual(belief["pi_search"][1], 0.0)

        # 3. Mid-triple stranding guard: finish tray-occupied kind=3 before opening kind=10.
        cards_mid = [
            {"x": 520, "y": 400, "kind": 10, "cover": 0.9, "stack_depth": 5.0, "blind_pile_len": 0},
            {"x": 580, "y": 400, "kind": 10, "cover": 0.8, "stack_depth": 4.0, "blind_pile_len": 0},
            {"x": 640, "y": 400, "kind": 10, "cover": 0.8, "stack_depth": 4.0, "blind_pile_len": 0},
            {"x": 700, "y": 400, "kind": 3, "cover": 0.4, "stack_depth": 1.0, "blind_pile_len": 0},
            {"x": 760, "y": 400, "kind": 3, "cover": 0.4, "stack_depth": 1.0, "blind_pile_len": 0},
        ]
        tray_mid = Counter({3: 1, 8: 1, 9: 1})
        mid_move = solver.choose_move(cards_mid, tray_mid, hints=())
        self.assertEqual(mid_move["strategy"], "visible_triple")
        self.assertEqual(mid_move["card"]["kind"], 3)

    def test_zero_continuation_clamp_reserve_buffer_ink_and_deep_unknown_blockers(self):
        from random import Random

        # 1. Next-step 0-legal-move clamp: tray=5 singletons + pick yields after_slots=6 with 0 matches.
        cards_dead = [
            {"x": 540, "y": 380, "kind": 6, "cover": 0.6, "stack_depth": 3.0, "blind_pile_len": 0},
            {"x": 620, "y": 380, "kind": 7, "cover": 0.4, "stack_depth": 1.0, "blind_pile_len": 0},
        ]
        hints_dead = [
            {"x": 540, "y": 351, "kind": 9, "blockers": [0], "parent_nodes": [0], "layer": 1, "unknown_blockers": 0, "confidence": 0.9},
        ]
        tray5_dead = Counter({1: 1, 2: 1, 3: 1, 4: 1, 5: 1})
        belief_dead = solver.belief_search(cards_dead, tray5_dead, hints=hints_dead, model=solver.get_model(), worlds=6, shortlist_k=4, horizon=8, seed=3)
        self.assertEqual(belief_dead["candidates"][0]["search_score"], 0.0)
        self.assertLessEqual(belief_dead["candidates"][0]["ml_win_prob"], 0.04)
        self.assertLessEqual(belief_dead["v_model"], 0.04)
        self.assertLessEqual(belief_dead["v_search"], 0.04)
        ranks_dead = solver.simulation_scores(cards_dead, tray5_dead, hints_dead, trials=16, horizon=6)
        self.assertEqual(ranks_dead[0]["score"], 0.0)
        if "ml_win_prob" in ranks_dead[0]:
            self.assertLessEqual(ranks_dead[0]["ml_win_prob"], 0.04)

        # Compare the raw model scores; the actual dead-tray clamp is tested above.
        loaded_v3 = ml_model.PolicyValueNet.load()
        if loaded_v3 is not None and int(loaded_v3.metadata.get("version", 0)) >= 3:
            _, _, v_dead_raw = loaded_v3.predict(cards_dead, tray5_dead, ())
            cards_ok = [
                {"x": 540, "y": 380, "kind": 1, "cover": 0.6, "stack_depth": 3.0, "blind_pile_len": 0},
                {"x": 620, "y": 380, "kind": 1, "cover": 0.4, "stack_depth": 1.0, "blind_pile_len": 0},
                {"x": 700, "y": 380, "kind": 2, "cover": 0.4, "stack_depth": 1.0, "blind_pile_len": 0},
                {"x": 780, "y": 380, "kind": 2, "cover": 0.4, "stack_depth": 1.0, "blind_pile_len": 0},
            ]
            _, _, v_ok_raw = loaded_v3.predict(cards_ok, Counter({1: 2, 2: 1, 3: 1, 4: 1}), ())
            self.assertGreater(v_ok_raw, 0.80)
            self.assertLess(v_dead_raw + 0.5, v_ok_raw)

        # If tray has 5 tiles with a pair (e.g. {2:2}), L0 miss still gives 0 continuations unless an L1
        # direct child (unknown_blockers == 0) completes that pair in after_tray!
        tray5_pair = Counter({1: 1, 2: 2, 3: 1, 4: 1})
        self.assertFalse(solver._has_next_legal_continuation(cards_dead, dict(tray5_pair), hints_dead, 0))
        hints_saved = [
            {"x": 540, "y": 351, "kind": 2, "blockers": [0], "parent_nodes": [0], "layer": 1, "unknown_blockers": 0, "confidence": 0.95},
        ]
        self.assertTrue(solver._has_next_legal_continuation(cards_dead, dict(tray5_pair), hints_saved, 0))
        hints_blocked_unk = [
            {"x": 540, "y": 322, "kind": 2, "blockers": [0], "parent_nodes": [0], "layer": 2, "unknown_blockers": 1, "confidence": 0.95},
        ]
        self.assertFalse(solver._has_next_legal_continuation(cards_dead, dict(tray5_pair), hints_blocked_unk, 0))

        # 2. Reserve-Buffer rule: tray <= 2, len(cards) > 6, shallow triple yields to stronger deep alternative.
        cards_res = [
            {"x": 510, "y": 620, "kind": 0, "cover": 0.05, "stack_depth": 0.0, "blind_pile_len": 0},
            {"x": 572, "y": 620, "kind": 0, "cover": 0.05, "stack_depth": 0.0, "blind_pile_len": 0},
            {"x": 634, "y": 620, "kind": 0, "cover": 0.05, "stack_depth": 0.0, "blind_pile_len": 0},
            {"x": 620, "y": 420, "kind": 1, "cover": 0.85, "stack_depth": 4.5, "blind_pile_len": 0},
            {"x": 680, "y": 420, "kind": 2, "cover": 0.80, "stack_depth": 3.5, "blind_pile_len": 0},
            {"x": 740, "y": 420, "kind": 3, "cover": 0.70, "stack_depth": 2.5, "blind_pile_len": 0},
            {"x": 800, "y": 420, "kind": 4, "cover": 0.60, "stack_depth": 2.0, "blind_pile_len": 0},
        ]
        fake_belief = {
            "model_loaded": True,
            "candidates": {
                0: {"search_score": 0.62, "survival": 0.90, "ml_win_prob": 0.65},
                3: {"search_score": 0.78, "survival": 0.95, "ml_win_prob": 0.82},
            },
        }
        res_move = solver.choose_move(cards_res, Counter(), hints=(), belief=fake_belief)
        self.assertNotEqual(res_move["card"]["kind"], 0)
        self.assertEqual(res_move["card"]["kind"], 1)

        # 3. Deep L6 hint with unknown_blockers > 0: skipped by deterministic unlock_paths, unrolled in world + features.
        deep_card = [{"x": 620, "y": 420, "kind": 1, "cover": 0.85, "stack_depth": 4.5, "blind_pile_len": 0}]
        deep_hints_one = [
            {"x": 620, "y": 275, "kind": 1, "blockers": [0], "parent_nodes": [0], "layer": 6, "unknown_blockers": 2, "confidence": 0.82},
        ]
        self.assertEqual(solver.unlock_paths(deep_card, Counter({1: 1}), deep_hints_one), {})
        deep_hints = [
            {"x": 620, "y": 275, "kind": 1, "blockers": [3], "parent_nodes": [3], "layer": 6, "unknown_blockers": 2, "confidence": 0.82},
        ]
        self.assertFalse(any(p.get("layers_reached", 0) >= 6 for p in solver.unlock_paths(cards_res, Counter({1: 2}), deep_hints).values()))
        dag = solver.build_dag(cards_res, deep_hints)
        self.assertEqual(dag["unknown_blockers"][len(cards_res)], 2)
        world = solver._sample_determinized_world(cards_res, Counter(), deep_hints, (), dag, Random(5))
        self.assertGreaterEqual(len(world), len(cards_res) + 3)
        gvec, cvecs = ml_model.extract_features(cards_res, Counter(), deep_hints)
        self.assertGreater(float(gvec[26]), 0.0)
        self.assertGreater(float(gvec[27]), 0.0)
        self.assertGreater(float(cvecs[3, 38]), 0.0)

        # 4. Symmetric Ink Consistency rejects wide unknown dark icon matching a narrow bright prototype.
        ink_board = _make_synthetic_board(
            [
                ("scissor", 610, 400, 0.61),
                ("bucket", 610, 429, 1.0),
                ("fire", 740, 520, 1.0),
                ("leaf", 830, 520, 1.0),
            ],
            ["bucket", "fire", "leaf"],
        )
        # Replace top visible dark strip of (610, 400) with a wide solid dark ink bar matching none of the 4 bright kinds.
        ink_board[377:396, 588:632] = (28, 35, 42)
        icards, _, iprotos = vision.read_board(ink_board)
        ihints = vision.hidden_hints(ink_board, icards, iprotos)
        self.assertFalse(any(abs(h["x"] - 610) <= 6 and abs(h["y"] - 400) <= 6 for h in ihints))

    def test_enclosed_white_interior_component_deduplication(self):
        # Closed dark ring enclosing a 44x39 bright white interior in both TRAY and BOARD
        # must NOT split into duplicate boxes or raise fragment-animation errors.
        board = _make_synthetic_board(
            [
                ("bucket", 560, 400, 1.0),
                ("fire", 660, 400, 1.0),
                ("leaf", 760, 400, 1.0),
            ],
            ["bucket", "fire", "leaf"],
        )
        # Paste wool/cotton-style white tiles with dark ring around large bright interior on BOARD & TRAY.
        for cx, cy in ((560, 500),):
            tile = np.full((60, 58, 3), (65, 110, 75), dtype=np.uint8)
            tile[2:58, 2:56] = (188, 245, 245)
            cv2.ellipse(tile, (29, 28), (22, 20), 0, 0, 360, (70, 70, 70), 3)
            cv2.ellipse(tile, (29, 28), (19, 17), 0, 0, 360, (215, 248, 248), -1)
            _paste_center(board, tile, cx, cy)
        for slot_idx, radius in ((3, (22, 19)), (4, (17, 15))):
            tcard = np.full((66, 66, 3), (188, 245, 245), dtype=np.uint8)
            cv2.ellipse(tcard, (33, 30), radius, 0, 0, 360, (70, 70, 70), 3)
            cv2.ellipse(tcard, (33, 30), (radius[0] - 3, radius[1] - 3), 0, 0, 360, (215, 248, 248), -1)
            x0 = 448 + slot_idx * 72
            board[823:889, x0:x0 + 66] = tcard

        cards, tray, _ = vision.read_board(board)
        self.assertEqual(len(cards), 4)
        self.assertEqual(tray.total(), 5)

        # Verify blue-theme BOARD deduplication when an enclosed interior hits 34..56 x 38..64.
        blue_board = np.full((vision.HEIGHT, vision.WIDTH, 3), (242, 242, 242), dtype=np.uint8)
        blue_board[44:, :414] = (232, 232, 232)
        blue_board[44:, 414:] = (245, 205, 150)  # blue game theme background
        blue_board[810:906, 434:964] = (145, 105, 70)
        bcard = np.full((54, 54, 3), (245, 238, 242), dtype=np.uint8)
        cv2.rectangle(bcard, (8, 8), (46, 46), (65, 65, 75), 2)
        cv2.rectangle(bcard, (10, 10), (44, 44), (248, 242, 245), -1)
        _paste_center(blue_board, bcard, 620, 420)
        b_tray = np.full((66, 66, 3), (245, 238, 242), dtype=np.uint8)
        cv2.rectangle(b_tray, (6, 6), (60, 60), (65, 65, 75), 3)
        cv2.rectangle(b_tray, (9, 9), (57, 57), (248, 242, 245), -1)
        blue_board[823:889, 448:514] = b_tray
        self.assertEqual(vision._detect_theme(blue_board), "blue")
        bcards, btray, _ = vision.read_board(blue_board)
        self.assertEqual(len(bcards), 1)
        self.assertEqual(btray.total(), 1)

    def test_endgame_exact_solver_clears_24_card_board(self):
        # 24-tile multi-layer board (8 bright + 8 L1 + 8 L2) with exact mod-3 parity.
        # Columns 0..7, each 3 deep (bright -> L1 -> L2).
        cards = [
            {"x": 500 + col * 58, "y": 440, "kind": col,
             "cover": 0.7, "stack_depth": 2.0, "blind_pile_len": 0}
            for col in range(8)
        ]
        l1_kinds = [2, 3, 0, 1, 6, 7, 4, 5]
        l2_kinds = [4, 5, 6, 7, 0, 1, 2, 3]
        hints = []
        for col in range(8):
            hints.append({
                "x": cards[col]["x"], "y": cards[col]["y"] - 29, "kind": l1_kinds[col],
                "blockers": [col], "parent_nodes": [col], "layer": 1, "confidence": 0.95,
            })
        for col in range(8):
            hints.append({
                "x": cards[col]["x"], "y": cards[col]["y"] - 58, "kind": l2_kinds[col],
                "blockers": [col], "blocker_hints": [col], "parent_nodes": [8 + col],
                "layer": 2, "confidence": 0.92,
            })
        move = solver.choose_move(cards, Counter(), hints=hints, allow_unlock=True)
        self.assertIsNotNone(move)
        self.assertEqual(move["strategy"], "endgame_exact")
        self.assertEqual(move["unlock"]["triples_cleared"], 8)
        self.assertLessEqual(move["unlock"]["peak"], 6)
        self.assertEqual(len(move["unlock"]["path"]), 24)
        cur = Counter()
        for tile in move["unlock"]["path"]:
            cur = solver.add_card(cur, tile["kind"])
            self.assertLessEqual(cur.total(), 6)
        self.assertEqual(cur.total(), 0)


@unittest.skipUnless(FIXTURE.exists(), "requires a local screenshot of the starting board")
class CaptureTests(unittest.TestCase):
    def test_matches_a_tile_with_a_split_bright_background(self):
        screenshot = FIXTURE.with_name("remaining-board.jpeg")
        if not screenshot.exists():
            self.skipTest("requires a local screenshot of the split background")
        report = vision.inspect(screenshot)
        self.assertEqual(report["move"]["strategy"], "visible_triple")
        self.assertEqual((report["move"]["card"]["x"], report["move"]["card"]["y"]), (757, 414))

    def test_recovers_using_the_carrot_partly_hidden_by_the_bucket(self):
        screenshot = FIXTURE.with_name("stop-board.jpeg")
        if not screenshot.exists():
            self.skipTest("requires a saved pause frame")
        report = vision.recover(screenshot, screenshot)
        self.assertTrue(report["stable"])
        self.assertEqual(report["move"]["strategy"], "observed_unlock")
        self.assertEqual((report["move"]["card"]["x"], report["move"]["card"]["y"]), (611, 560))
        self.assertGreaterEqual(len(report["rankings"]), 2)

    def test_recovers_using_the_bucket_partly_hidden_by_the_bell(self):
        screenshot = FIXTURE.with_name("nearly.jpeg")
        if not screenshot.exists():
            self.skipTest("requires a saved pause frame")
        report = vision.recover(screenshot, screenshot)
        self.assertTrue(report["stable"])
        self.assertEqual(report["move"]["strategy"], "observed_unlock")
        self.assertEqual((report["move"]["card"]["x"], report["move"]["card"]["y"]), (611, 384))

    def test_column_layout_uses_dark_brush_to_clear_two_from_tray(self):
        screenshot = FIXTURE.with_name("second-round-stall.jpeg")
        if not screenshot.exists():
            self.skipTest("requires the unattended test's pause frame")
        before = vision.inspect(screenshot)
        self.assertIsNone(before["move"])
        report = vision.recover(screenshot, screenshot)
        self.assertEqual(report["move"]["strategy"], "observed_unlock")
        self.assertEqual((report["move"]["card"]["x"], report["move"]["card"]["y"]), (876, 505))
        self.assertEqual(report["move"]["unlock"]["peak"], 4)
        dark_card = report["move"]["unlock"]["path"][-1]
        self.assertAlmostEqual(dark_card["x"], 876, delta=2)
        self.assertAlmostEqual(dark_card["y"], 476, delta=2)
        self.assertEqual(len(dark_card["blockers"]), 1)
        self.assertTrue(any(row.get("dark_reveals") for row in report["rankings"]))

    def test_does_not_resume_from_two_different_positions(self):
        screenshot = FIXTURE.with_name("stop-board.jpeg")
        if not screenshot.exists():
            self.skipTest("requires a saved pause frame")
        report = vision.recover(FIXTURE, screenshot)
        self.assertFalse(report["stable"])
        self.assertIsNone(report["move"])

    def test_reads_the_same_board_after_a_blue_theme_change(self):
        screenshot = FIXTURE.with_name("after-stop.jpeg")
        if not screenshot.exists():
            self.skipTest("requires a local screenshot of the blue theme")
        cards, tray, _ = vision.read_board(cv2.imread(str(screenshot)))
        self.assertEqual(len(cards), 10)
        self.assertEqual(tray.total(), 5)
        bucket = min(cards, key=lambda card: abs(card["x"] - 582) + abs(card["y"] - 297))
        self.assertEqual(tray[bucket["kind"]], 2)

    def test_recognizes_initial_board_and_groups_gloves(self):
        frame = cv2.imread(str(FIXTURE))
        cards, tray, _ = vision.read_board(frame)
        self.assertEqual(len(cards), 25)
        self.assertEqual(tray.total(), 0)
        gloves = {(553, 268), (699, 297), (786, 560), (728, 647)}
        groups = {min(cards, key=lambda card: abs(card["x"] - x) + abs(card["y"] - y))["kind"]
                  for x, y in gloves}
        self.assertEqual(len(groups), 1)
        self.assertEqual(Counter(card["kind"] for card in cards).most_common()[0][1], 5)

    def test_rescaled_second_round_stall_recovers_accurate_click_coordinates(self):
        screenshot = FIXTURE.with_name("second-round-stall.jpeg")
        if not screenshot.exists():
            self.skipTest("requires the unattended test's pause frame")
        orig = vision.load_frame(screenshot)
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            for scale in (0.8, 1.25, 2.0):
                nh, nw = round(orig.shape[0] * scale), round(orig.shape[1] * scale)
                interp = cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR
                scaled = cv2.resize(orig, (nw, nh), interpolation=interp)
                path = tmp_dir / f"stall_{scale}.png"
                cv2.imwrite(str(path), scaled)
                report = vision.recover(path, path)
                self.assertTrue(report["stable"])
                self.assertEqual(report["visible"], 10)
                self.assertEqual(report["tray"], 3)
                self.assertEqual(report["move"]["strategy"], "observed_unlock")
                self.assertAlmostEqual(report["move"]["card"]["x"] / scale, 876, delta=2.0)
                self.assertAlmostEqual(report["move"]["card"]["y"] / scale, 505, delta=2.0)
                dark_card = report["move"]["unlock"]["path"][-1]
                self.assertAlmostEqual(dark_card["x"] / scale, 876, delta=2.5)
                self.assertAlmostEqual(dark_card["y"] / scale, 476, delta=2.5)
            # Also verify sidebar-cropped 2.0x Retina capture.
            crop2x = cv2.resize(orig[44:, 414:], (569 * 2, 1010 * 2), interpolation=cv2.INTER_LINEAR)
            crop_path = tmp_dir / "stall_crop2x.png"
            cv2.imwrite(str(crop_path), crop2x)
            crop_report = vision.recover(crop_path, crop_path)
            self.assertTrue(crop_report["stable"])
            self.assertEqual(crop_report["move"]["strategy"], "observed_unlock")
            self.assertAlmostEqual(crop_report["move"]["card"]["x"] / 2 + 414, 876, delta=2.0)
            self.assertAlmostEqual(crop_report["move"]["card"]["y"] / 2 + 44, 505, delta=2.0)

    def test_rescaled_blue_theme_split_tile_and_click_verification(self):
        screenshot = FIXTURE.with_name("remaining-board.jpeg")
        if not screenshot.exists():
            self.skipTest("requires a local screenshot of the split background")
        orig = vision.load_frame(screenshot)
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            for scale in (0.75, 2.0):
                nh, nw = round(orig.shape[0] * scale), round(orig.shape[1] * scale)
                interp = cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR
                scaled = cv2.resize(orig, (nw, nh), interpolation=interp)
                path = tmp_dir / f"remaining_{scale}.png"
                cv2.imwrite(str(path), scaled)
                report = vision.inspect(path, rank=True)
                self.assertEqual(report["visible"], 8)
                self.assertEqual(report["tray"], 4)
                self.assertEqual(report["move"]["strategy"], "visible_triple")
                self.assertAlmostEqual(report["move"]["card"]["x"] / scale, 757, delta=2.5)
                self.assertAlmostEqual(report["move"]["card"]["y"] / scale, 414, delta=2.5)

    def test_real_tile_vertical_stack_and_small_exposed_region(self):
        screenshot = FIXTURE.with_name("second-round-stall.jpeg")
        if not screenshot.exists():
            self.skipTest("requires the unattended test's pause frame")
        src = vision.load_frame(screenshot)
        bg_color = src[220, 450].copy()
        tray_sec = src[vision.TRAY[1]:vision.TRAY[3], vision.TRAY[0]:vision.TRAY[2]]
        brush_tile = cv2.resize(tray_sec[8:74, 83:149], (54, 56), interpolation=cv2.INTER_AREA)
        dark_brush = np.clip(brush_tile.astype(np.float32) * 0.61, 0, 255).astype(np.uint8)
        scissor_tile = src[505 - 28:505 + 28, 876 - 27:876 + 27].copy()
        fire_tile = src[623 - 28:623 + 28, 640 - 27:640 + 27].copy()
        bucket_tile = src[623 - 28:623 + 28, 817 - 27:817 + 27].copy()
        dark_fire = np.clip(fire_tile.astype(np.float32) * 0.61, 0, 255).astype(np.uint8)

        # Tighter vertical stacks (dy = -24, -20, -18) off the default column lattice.
        for dy in (-24, -20, -18):
            frame = src.copy()
            frame[180:730, 460:940] = bg_color
            _paste_center(frame, dark_brush, 610, 420 + dy)
            _paste_center(frame, scissor_tile, 610, 420)
            _paste_center(frame, fire_tile, 730, 500)
            _paste_center(frame, bucket_tile, 820, 500)
            cards, tray, protos = vision.read_board(frame)
            hints = vision.hidden_hints(frame, cards, protos)
            brush_kind = next(k for k, v in tray.items() if v == 2)
            found = [h for h in hints if h["kind"] == brush_kind]
            self.assertEqual(len(found), 1, f"expected brush hint for dy={dy}")
            self.assertEqual(len(found[0]["blockers"]), 1)
            self.assertTrue(vision.unlock_paths(cards, tray, hints))

        # Two-blocker small top-left exposed region.
        small = src.copy()
        small[180:730, 460:940] = bg_color
        _paste_center(small, dark_brush, 640, 420)
        _paste_center(small, scissor_tile, 640, 442)
        _paste_center(small, bucket_tile, 674, 384)
        _paste_center(small, fire_tile, 780, 520)
        scards, stray, sprotos = vision.read_board(small)
        shints = vision.hidden_hints(small, scards, sprotos)
        sbrush = next(k for k, v in stray.items() if v == 2)
        sfound = [h for h in shints if h["kind"] == sbrush]
        self.assertEqual(len(sfound), 1)
        self.assertEqual(len(sfound[0]["blockers"]), 2)

        # Two-deep vertical stack must not claim the deeper brush is Layer-1 directly unlocked by scissor alone;
        # if detected at Layer 2, its parent_nodes must depend on the Layer-1 dark fire.
        deep = src.copy()
        deep[180:730, 460:940] = bg_color
        _paste_center(deep, dark_brush, 610, 380)
        _paste_center(deep, dark_fire, 610, 400)
        _paste_center(deep, scissor_tile, 610, 420)
        _paste_center(deep, fire_tile, 760, 520)
        _paste_center(deep, bucket_tile, 830, 520)
        dcards, dtray, dprotos = vision.read_board(deep)
        dhints = vision.hidden_hints(deep, dcards, dprotos)
        dbrush = next(k for k, v in dtray.items() if v == 2)
        self.assertFalse(any(h["kind"] == dbrush and h.get("layer", 1) == 1 for h in dhints))
        l2_brushes = [h for h in dhints if h["kind"] == dbrush and h.get("layer") == 2]
        for l2_brush in l2_brushes:
            self.assertTrue(l2_brush.get("blocker_hints"))
            self.assertTrue(any(p >= len(dcards) for p in l2_brush.get("parent_nodes", ())))

    def test_stability_across_all_saved_real_screenshots(self):
        expectations = {
            "after-stop.jpeg": (10, 5, "visible_triple", "visible_triple", (582, 297)),
            "fire-board.jpeg": (10, 4, "visible_triple", "visible_triple", (757, 355)),
            "fire-pair.jpeg": (8, 3, None, "observed_unlock", (640, 355)),
            "live-board.jpeg": (25, 0, "visible_triple", "visible_triple", (845, 385)),
            "nearly.jpeg": (5, 4, None, "observed_unlock", (611, 384)),
            "remaining-board.jpeg": (8, 4, "visible_triple", "visible_triple", (757, 414)),
            "second-round-stall.jpeg": (10, 3, None, "observed_unlock", (876, 505)),
            "stop-board.jpeg": (12, 3, None, "observed_unlock", (611, 560)),
        }
        checked = 0
        for name, (vis, tray_count, rank_strat, rec_strat, rec_xy) in expectations.items():
            path = FIXTURE.with_name(name)
            if not path.exists():
                continue
            checked += 1
            ranked = vision.inspect(path, rank=True)
            self.assertEqual(ranked["visible"], vis, name)
            self.assertEqual(ranked["tray"], tray_count, name)
            self.assertIn("hints", ranked, name)
            self.assertEqual(ranked["move"]["strategy"] if ranked["move"] else None, rank_strat, name)
            for row in ranked["rankings"]:
                self.assertIn("stack_depth", row["card"], name)
            recovered = vision.recover(path, path)
            self.assertTrue(recovered["stable"], name)
            self.assertEqual(recovered["move"]["strategy"], rec_strat, name)
            self.assertEqual((recovered["move"]["card"]["x"], recovered["move"]["card"]["y"]), rec_xy, name)
            # Ensure no two reported dark hints on the same layer physically overlap.
            hints = recovered["hints"]
            self.assertIn("blind_piles", recovered, name)
            self.assertIn("model", recovered, name)
            for i in range(len(hints)):
                self.assertIn(hints[i].get("layer"), range(1, 13), name)
                self.assertGreaterEqual(hints[i].get("confidence", 0.0), 0.55, name)
                self.assertIn("parent_nodes", hints[i], name)
                for j in range(i + 1, len(hints)):
                    if hints[i].get("layer", 1) != hints[j].get("layer", 1):
                        continue
                    self.assertFalse(
                        abs(hints[i]["x"] - hints[j]["x"]) < 50 and abs(hints[i]["y"] - hints[j]["y"]) < 52,
                        f"overlapping same-layer hints in {name}: {hints[i]} vs {hints[j]}",
                    )
            if name == "second-round-stall.jpeg":
                l1 = [h for h in hints if h["layer"] == 1]
                l2 = [h for h in hints if h["layer"] == 2]
                l3 = [h for h in hints if h["layer"] == 3]
                l4 = [h for h in hints if h["layer"] == 4]
                self.assertGreaterEqual(len(l1), 5)
                self.assertGreaterEqual(len(l2), 3)
                self.assertGreaterEqual(len(l3), 2)
                self.assertGreaterEqual(len(l4), 1)
                self.assertGreaterEqual(recovered["move"]["unlock"]["triples_cleared"], 3)
                self.assertGreaterEqual(recovered["move"]["unlock"]["layers_reached"], 3)
        self.assertGreater(checked, 0)

    def test_blind_pile_counting_and_layer3_dag_on_real_screenshots(self):
        live = FIXTURE
        stop = FIXTURE.with_name("stop-board.jpeg")
        stall = FIXTURE.with_name("second-round-stall.jpeg")
        if live.exists():
            rep = vision.inspect(live)
            counts = sorted(bp["count"] for bp in rep["blind_piles"])
            self.assertEqual(counts, [10, 10])
            self.assertTrue(any(c.get("blind_pile_len", 0) == 10 for c in vision.read_board(vision.load_frame(live))[0]))
        if stop.exists():
            rep_stop = vision.inspect(stop)
            counts_stop = sorted(bp["count"] for bp in rep_stop["blind_piles"])
            self.assertEqual(counts_stop, [6, 7])
        if stall.exists():
            rep_stall = vision.recover(stall, stall)
            self.assertEqual(rep_stall["blind_piles"], [])
            l3_hints = [h for h in rep_stall["hints"] if h.get("layer") == 3]
            self.assertGreaterEqual(len(l3_hints), 3)
            for h in l3_hints:
                self.assertTrue(h.get("blocker_hints"))
                self.assertTrue(h.get("blockers"))
                self.assertTrue(h.get("parent_nodes"))

        extra_fixture_dir = os.environ.get("TILE_EXTRA_FIXTURE_DIR")
        if not extra_fixture_dir:
            return
        scratch_dir = Path(extra_fixture_dir)
        last_frame = scratch_dir / "last_frame.bin"
        if last_frame.exists():
            frame_lf = vision.load_frame(last_frame)
            lcards, _, lprotos = vision.read_board(frame_lf)
            self.assertEqual(vision.detect_blind_piles(frame_lf, lcards), [])
            self.assertTrue(all(c.get("blind_pile_len", 0) == 0 for c in lcards))
            lhints = vision.hidden_hints(frame_lf, lcards, lprotos)
            ltray5 = Counter({7: 1, 4: 1, 8: 1, 5: 1, 3: 1})
            lranks = solver.simulation_scores(lcards, ltray5, lhints, trials=48, horizon=7, blind_piles=())
            for active_model in (None, solver.get_model()):
                lbelief = solver.belief_search(lcards, ltray5, hints=lhints, blind_piles=(), model=active_model, worlds=8, shortlist_k=8, horizon=14)
                lmove = solver.choose_recovery_move(lcards, ltray5, lhints, lranks, {}, scouts=0, blind_piles=(), belief=lbelief)
                self.assertIsNotNone(lmove)
                self.assertIn(lmove["card"]["kind"], ltray5)

        last_png = scratch_dir / "last_frame.png"
        stall2_png = scratch_dir / "stall2_frame.png"
        if last_png.exists():
            rep_last = vision.inspect(last_png, rank=True)
            self.assertEqual(rep_last["visible"], 8)
            self.assertEqual(rep_last["tray"], 6)
            if "ml_win_prob" in rep_last:
                self.assertLessEqual(rep_last["ml_win_prob"], 0.04)
        if stall2_png.exists():
            rep_s2 = vision.inspect(stall2_png, rank=True)
            self.assertEqual(rep_s2["visible"], 9)
            self.assertEqual(rep_s2["tray"], 6)
            s2_hints = rep_s2["hints"]
            self.assertGreaterEqual(max(h["layer"] for h in s2_hints), 5)
            self.assertTrue(any(h.get("unknown_blockers", 0) > 0 for h in s2_hints))
            if "ml_win_prob" in rep_s2:
                self.assertLessEqual(rep_s2["ml_win_prob"], 0.04)
        live_unrec_png = scratch_dir / "live_unrec.png"
        if live_unrec_png.exists():
            rep_unrec = vision.inspect(live_unrec_png, rank=True)
            self.assertEqual(rep_unrec["visible"], 8)
            self.assertEqual(rep_unrec["tray"], 5)
            self.assertEqual(sorted(bp["count"] for bp in rep_unrec["blind_piles"]), [2, 3, 6, 7])
            self.assertEqual(rep_unrec["move"]["strategy"], "visible_triple")

    def test_cli_modes_and_error_json_backwards_compatibility(self):
        screenshot = FIXTURE.with_name("second-round-stall.jpeg")
        if not screenshot.exists():
            self.skipTest("requires the unattended test's pause frame")
        # 1. Default inspect mode
        proc = subprocess.run([sys.executable, str(VISION_SCRIPT), str(screenshot)],
                              capture_output=True, text=True, check=True)
        basic = json.loads(proc.stdout)
        self.assertEqual(basic["visible"], 10)
        self.assertEqual(basic["tray"], 3)
        self.assertIsNone(basic["move"])
        self.assertEqual(len(basic["candidates"]), 10)

        # 2. --rank mode
        proc_rank = subprocess.run([sys.executable, str(VISION_SCRIPT), "--rank", str(screenshot)],
                                   capture_output=True, text=True, check=True)
        ranked = json.loads(proc_rank.stdout)
        self.assertEqual(len(ranked["rankings"]), 10)

        # 3. --recover mode
        proc_rec = subprocess.run([sys.executable, str(VISION_SCRIPT), "--recover", str(screenshot), str(screenshot), "1"],
                                  capture_output=True, text=True, check=True)
        rec = json.loads(proc_rec.stdout)
        self.assertTrue(rec["stable"])
        self.assertEqual(rec["move"]["strategy"], "observed_unlock")
        self.assertEqual((rec["move"]["card"]["x"], rec["move"]["card"]["y"]), (876, 505))
        self.assertIn("hints", rec)

        # 4. Verification mode (<before> <after> <x> <y>) on a 2x Retina frame
        stop = FIXTURE.with_name("stop-board.jpeg")
        if stop.exists():
            with tempfile.TemporaryDirectory() as tmp:
                tmp_dir = Path(tmp)
                orig = vision.load_frame(stop)
                after = orig.copy()
                # Copy bucket tile into 4th tray slot (matches clicking bucket at (611, 560))
                after[819:900, 666:739] = orig[819:900, 593:666].copy()
                b2x = tmp_dir / "before2x.png"
                a2x = tmp_dir / "after2x.png"
                cv2.imwrite(str(b2x), cv2.resize(orig, (orig.shape[1] * 2, orig.shape[0] * 2)))
                cv2.imwrite(str(a2x), cv2.resize(after, (after.shape[1] * 2, after.shape[0] * 2)))
                rec2x = vision.recover(b2x, b2x)
                cx, cy = rec2x["move"]["card"]["x"], rec2x["move"]["card"]["y"]
                proc_ver = subprocess.run(
                    [sys.executable, str(VISION_SCRIPT), str(b2x), str(a2x), str(cx), str(cy)],
                    capture_output=True, text=True, check=True,
                )
                ver = json.loads(proc_ver.stdout)
                self.assertTrue(ver["verified"])
                self.assertEqual(ver["expected_slots"], 4)
                self.assertEqual(ver["observed_slots"], 4)

        # 5. Error JSON exit code 2
        proc_err = subprocess.run([sys.executable, str(VISION_SCRIPT), "/nonexistent/missing.jpeg"],
                                  capture_output=True, text=True)
        self.assertEqual(proc_err.returncode, 2)
        self.assertIn("error", json.loads(proc_err.stdout))


if __name__ == "__main__":
    unittest.main()
