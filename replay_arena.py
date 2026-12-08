"""Offline real-game deep-search replay benchmark & Hard-Mining RL sample extractor."""
from collections import Counter
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

import numpy as np

import atlas
import ml_model
import solver
import vision


def evaluate_frames(frame_paths, *, deep=True, prop_alert=False):
    """Run Global Icon Atlas + Deep CVaR Information-Set search over real saved frames."""
    results = []
    for raw in frame_paths:
        path = Path(raw)
        if not path.exists():
            continue
        with TemporaryDirectory() as tmp:
            mem = Path(tmp) / "mem.json"
            state = vision.recover(
                path, path, memory_path=mem, adaptive=True, deep=deep, prop_alert=prop_alert
            )
        move = state.get("move")
        ls = state.get("long_search") or {}
        hints = state.get("hints") or []
        ironclad = sum(1 for h in hints if h.get("certainty_tier") != "probabilistic")
        probabilistic = len(hints) - ironclad
        results.append({
            "frame": path.name,
            "path": str(path),
            "visible": state.get("visible"),
            "tray": state.get("tray"),
            "hints_total": len(hints),
            "hints_ironclad": ironclad,
            "hints_probabilistic": probabilistic,
            "blind_piles": len(state.get("blind_piles") or ()),
            "move": (
                {
                    "x": move["card"]["x"],
                    "y": move["card"]["y"],
                    "kind": move["card"]["kind"],
                    "strategy": move.get("strategy"),
                    "modeled_score": move.get("modeled_score"),
                    "cvar25": move.get("cvar25"),
                    "dead_rate": move.get("sample_dead_rate"),
                }
                if move else None
            ),
            "tier": ls.get("tier"),
            "worlds": ls.get("worlds"),
            "elapsed_ms": ls.get("elapsed_ms"),
            "best_cvar25": ls.get("best_cvar25"),
            "prop_alert": state.get("prop_alert"),
        })
    return {
        "atlas": atlas.atlas_summary(),
        "evaluated": len(results),
        "results": results,
    }


def mine_recorded_samples(records_dir, max_samples=600):
    """Extract real-board PolicyValueNet calibration samples from saved Flight Recorder sessions."""
    base = Path(records_dir)
    if not base.exists():
        return []
    samples = []
    for session_dir in sorted(base.glob("session-*"), reverse=True):
        meta_path = session_dir / "meta.json"
        steps_dir = session_dir / "steps"
        if not meta_path.exists() or not steps_dir.exists():
            continue
        try:
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        won = bool(meta.get("boardCleared"))
        step_files = sorted(steps_dir.glob("step-*.json"))
        total_steps = len(step_files)
        for idx, step_file in enumerate(step_files):
            try:
                step_data = json.loads(step_file.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                continue
            analysis = step_data.get("analysis") or {}
            rankings = analysis.get("rankings") or []
            if not rankings:
                continue
            cards = [row["card"] for row in rankings if isinstance(row.get("card"), dict)]
            if not cards:
                continue
            tray_total = int(analysis.get("tray", 0))
            # Reconstruct tray distribution cleanly from rankings after_slots delta when exact tray dict isn't saved.
            tray = Counter()
            for row in rankings:
                c = row.get("card")
                if not c or "after_slots" not in row:
                    continue
                delta = int(row["after_slots"]) - tray_total
                if delta == -2:
                    tray[c["kind"]] = 2
            rem_slots = max(0, tray_total - tray.total())
            dummy_kind = 900
            while rem_slots > 0:
                tray[dummy_kind] = 1
                dummy_kind += 1
                rem_slots -= 1

            hints = analysis.get("hints") or ()
            blind_piles = analysis.get("blind_piles") or ()
            gvec, cvecs = ml_model.extract_features(cards, tray, hints=hints, blind_piles=blind_piles)
            n = len(cards)
            if cvecs.shape[0] != n or n == 0:
                continue

            # Build soft policy target from deep CVaR composite scores.
            raw_scores = np.zeros(n, dtype=np.float32)
            for i, row in enumerate(rankings):
                ls = row.get("long_search") or {}
                raw_scores[i] = float(ls.get("composite", row.get("score", 0.0)))
            legal_mask = cvecs[:, 0] > 0.5
            if not np.any(legal_mask):
                continue
            logits = np.where(legal_mask, raw_scores * 6.0, -1e9)
            logits -= float(np.max(logits))
            exps = np.where(legal_mask, np.exp(logits), 0.0)
            pi_target = (exps / max(1e-8, float(exps.sum()))).astype(np.float32)

            chosen = (step_data.get("move") or analysis.get("move") or {}).get("card")
            action_idx = int(np.argmax(pi_target))
            if chosen:
                found = next(
                    (i for i, c in enumerate(cards) if c.get("x") == chosen.get("x") and c.get("y") == chosen.get("y")),
                    None,
                )
                if found is not None and legal_mask[found]:
                    action_idx = found

            dist_from_end = max(0, total_steps - 1 - idx)
            if won:
                v_target = 0.85 + 0.15 * max(0.0, 1.0 - dist_from_end / max(1.0, total_steps))
            else:
                # Near a real stall/loss, strongly calibrate value downward so tight-slot blunders are penalized.
                cvar_est = float(raw_scores[action_idx])
                decay = 0.25 if dist_from_end <= 4 else 0.55
                v_target = float(min(0.45, cvar_est * decay))
            q_target = float(np.clip(0.5 * v_target + 0.5 * raw_scores[action_idx], 0.02, 0.98))
            samples.append((gvec, cvecs, pi_target, action_idx, float(v_target), q_target, 0.85))
            if len(samples) >= max_samples:
                return samples
    return samples


if __name__ == "__main__":
    deep_flag = "--fast" not in sys.argv[1:]
    prop_flag = "--prop-alert" in sys.argv[1:]
    paths = [a for a in sys.argv[1:] if not a.startswith("--")]
    if not paths:
        work_dir = Path(__file__).resolve().parent.parent
        paths = [
            work_dir / "opening-posterior-real-run" / "frame-008-stopped-15.png",
            work_dir / "long-search-real-run" / "frame-009-stopped-15.png",
            work_dir / "second-round-stall.jpeg",
            work_dir / "stop-board.jpeg",
        ]
    print(json.dumps(evaluate_frames(paths, deep=deep_flag, prop_alert=prop_flag), ensure_ascii=False, indent=2))
