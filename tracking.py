"""Association of observed tile positions across screenshot and click transitions."""
from math import hypot

RADIUS = 10


def _distance(left, right):
    return hypot(left["x"] - right["x"], left["y"] - right["y"])


def _assign(previous, current):
    pairs = sorted(
        (distance, before, after) for before, old in enumerate(previous) for after, new in enumerate(current)
        if (distance := _distance(old, new)) <= RADIUS
    )
    assigned = {}
    used = set()
    for _, before, after in pairs:
        if before not in used and after not in assigned:
            assigned[after] = previous[before]
            used.add(before)
    return assigned


def frames_agree(first, second):
    if len(first) != len(second):
        return False
    matched = _assign(first, second)
    return len(matched) == len(second) and all(
        old["kind"] == second[index]["kind"] for index, old in matched.items()
    )


def _dark_entries(previous, hints, fresh):
    assigned = _assign(previous, hints)
    tracked = []
    for index, hint in enumerate(hints):
        probability = float(hint.get("confidence", 0.85))
        original = int(hint["kind"])
        old = assigned.get(index)
        # Neighboring frames share pixels. Keep prior alternatives without treating every capture as independent.
        support = {original: probability}
        frames = 1
        if old:
            frames = old["frames_seen"] + int(fresh)
            for candidate in old["kind_options"]:
                kind = candidate["kind"]
                weight = float(candidate["probability"])
                if kind == original:
                    support[kind] = max(support[kind], weight)
                else:
                    support[kind] = max(support.get(kind, 0), weight * (0.66 if fresh else 1))
        best = sorted(support, key=support.get, reverse=True)[:3]
        total = sum(support[kind] for kind in best)
        denominator = max(total, 1.0)
        options = [{"kind": kind, "probability": round(support[kind] / denominator, 4)} for kind in best]
        # Geometry still comes from current pixels. Contradictory labels are ineligible for certain chains.
        hint["kind_options"] = options
        hint["frames_seen"] = frames
        if len(options) > 1:
            hint["confidence"] = min(probability, next(
                (row["probability"] for row in options if row["kind"] == original), 0
            ))
            if options[0]["probability"] < 0.84:
                hint["certainty_tier"] = "probabilistic"
        tracked.append({"x": hint["x"], "y": hint["y"], "kind": original,
                        "kind_options": options, "frames_seen": frames})
    return tracked


def record_expected_unlocks(memory, theme, clicked_point, cards, hints, clicked_index=None):
    """Store L1 dark hints predicted to flip bright immediately after clicking `clicked_point`."""
    if memory is None or not theme or not clicked_point:
        return
    if clicked_index is None:
        clicked_index = next(
            (i for i, card in enumerate(cards)
             if hypot(card["x"] - clicked_point[0], card["y"] - clicked_point[1]) <= RADIUS),
            None,
        )
    if clicked_index is None:
        memory.pop("expected_unlocks", None)
        return
    expected = []
    for hint in hints or ():
        if int(hint.get("unknown_blockers", 0)) > 0:
            continue
        parents = hint.get("parent_nodes")
        if parents is None:
            parents = hint.get("blockers", ())
        if list(parents) == [clicked_index]:
            expected.append({
                "x": round(float(hint["x"]), 1),
                "y": round(float(hint["y"]), 1),
                "kind": int(hint["kind"]),
                "layer": int(hint.get("layer", 1)),
            })
    memory["expected_unlocks"] = {
        "theme": theme,
        "point": [round(float(clicked_point[0]), 1), round(float(clicked_point[1]), 1)],
        "targets": expected,
    }


def calibrate_occlusion(memory, theme, clicked_point, after_cards):
    """Compare expected L1 dark unlocks against actual newly revealed bright cards.

    If a dark tile expected to flip bright remained covered, record a persistent
    session occlusion override so future frames stop treating it as a single-click unlock.
    """
    if memory is None or not theme:
        return {}
    pending = memory.pop("expected_unlocks", None)
    if not pending or pending.get("theme") != theme:
        return {}
    if clicked_point and hypot(pending["point"][0] - clicked_point[0], pending["point"][1] - clicked_point[1]) > RADIUS:
        return {}
    overrides_by_theme = memory.setdefault("occlusion_overrides", {})
    overrides = overrides_by_theme.setdefault(theme, [])
    # Clean any existing override whose tile has now flipped bright.
    remaining_overrides = [
        ov for ov in overrides
        if not any(hypot(card["x"] - ov["x"], card["y"] - ov["y"]) <= 15.0 for card in after_cards)
    ]
    unlocked = 0
    missed = 0
    for target in pending.get("targets", ()):
        tx, ty = float(target["x"]), float(target["y"])
        if any(hypot(card["x"] - tx, card["y"] - ty) <= 16.0 for card in after_cards):
            unlocked += 1
        else:
            missed += 1
            existing = next(
                (ov for ov in remaining_overrides if hypot(ov["x"] - tx, ov["y"] - ty) <= 14.0),
                None,
            )
            if existing is not None:
                existing["extra_unknown"] = min(4, int(existing.get("extra_unknown", 1)) + 1)
                existing["misses"] = int(existing.get("misses", 1)) + 1
            else:
                remaining_overrides.append({
                    "x": round(tx, 1),
                    "y": round(ty, 1),
                    "extra_unknown": 1,
                    "misses": 1,
                })
    overrides_by_theme[theme] = remaining_overrides[-48:]
    return {
        "expected": len(pending.get("targets", ())),
        "unlocked": unlocked,
        "missed": missed,
        "overrides_active": len(overrides_by_theme[theme]),
    }


def observe(memory, theme, cards, hints, fingerprint, clicked=None):
    old = memory.get("tracks") or {}
    if old.get("theme") != theme:
        old = {}
    fresh = old.get("fingerprint") != fingerprint
    previous = old.get("bright", [])
    observed_dark = old.get("dark", [])
    next_id = old.get("next_id", 1)
    hits = old.get("verified_dark_labels", 0)
    misses = old.get("corrected_dark_labels", 0)
    removed = None
    if clicked and fresh and previous:
        target = {"x": clicked[0], "y": clicked[1]}
        match = min(previous, key=lambda entry: _distance(entry, target))
        if _distance(match, target) <= RADIUS:
            removed = match["track_id"]
    assigned = _assign([card for card in previous if card["track_id"] != removed], cards)
    new_indices = []
    kind_conflicts = 0
    for index, card in enumerate(cards):
        prior = assigned.get(index)
        if prior and prior["kind"] == card["kind"]:
            card["track_id"] = prior["track_id"]
        else:
            card["track_id"] = next_id
            next_id += 1
            if prior:
                kind_conflicts += 1
            else:
                new_indices.append(index)
    if clicked and fresh:
        revealed = [cards[i] for i in new_indices]
        for position, matched in _assign(observed_dark, revealed).items():
            if int(revealed[position]["kind"]) == int(matched["kind"]):
                hits += 1
            else:
                misses += 1
        if revealed:
            matched_dark = _assign(revealed, observed_dark)
            observed_dark = [row for i, row in enumerate(observed_dark) if i not in matched_dark]

    observed_dark = _dark_entries(observed_dark, hints, fresh) if hints is not None else observed_dark
    memory["tracks"] = {
        "theme": theme, "fingerprint": fingerprint, "next_id": next_id,
        "bright": [{key: card[key] for key in ("x", "y", "kind", "track_id")} for card in cards],
        "dark": observed_dark, "verified_dark_labels": hits, "corrected_dark_labels": misses,
    }
    reveal_tracks = [cards[i]["track_id"] for i in new_indices] if clicked and fresh and removed else None
    return {"tracked_bright": len(cards), "tracked_dark": len(observed_dark),
            "new_bright": len(new_indices) if fresh else 0, "reveal_tracks": reveal_tracks,
            "kind_conflicts": kind_conflicts,
            "verified_dark_labels": hits, "corrected_dark_labels": misses}
