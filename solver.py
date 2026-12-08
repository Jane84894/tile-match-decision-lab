"""High-dimensional multi-layer DAG planner and belief-state simulator for tile matching."""
from collections import Counter
import os
from pathlib import Path
from random import Random

import numpy as np

import ml_model

_MODEL_CACHE = {"path": None, "mtime": None, "model": None}


def get_model(weights_path=None):
    """Lazily load and mtime-cache the trained PolicyValueNet if weights exist."""
    path = Path(weights_path) if weights_path is not None else ml_model.DEFAULT_WEIGHTS_PATH
    try:
        mtime = os.path.getmtime(path)
    except OSError:
        _MODEL_CACHE.update({"path": str(path), "mtime": None, "model": None})
        return None
    if _MODEL_CACHE["path"] == str(path) and _MODEL_CACHE["mtime"] == mtime:
        return _MODEL_CACHE["model"]
    model = ml_model.PolicyValueNet.load(path)
    _MODEL_CACHE.update({"path": str(path), "mtime": mtime, "model": model})
    return model


def model_info(weights_path=None):
    model = get_model(weights_path)
    if model is None:
        return {"loaded": False}
    return {"loaded": True, **model.metadata}


def add_card(tray, kind):
    updated = tray.copy()
    updated[kind] += 1
    if updated[kind] == 3:
        del updated[kind]
    return updated


def _add_card_tuple(tray_tuple, kind):
    items = dict(tray_tuple)
    count = items.get(kind, 0) + 1
    cleared = 0
    if count == 3:
        del items[kind]
        cleared = 1
    else:
        items[kind] = count
    return tuple(sorted(items.items())), sum(items.values()), cleared


def _tray_to_tuple(tray):
    return tuple(sorted((k, v) for k, v in tray.items() if v > 0))


def _after_tray_stats(tray_counts, kind):
    """Return (after_total, after_distinct, after_pairs, after_singletons) after picking `kind`."""
    total = 0
    distinct = 0
    pairs = 0
    for v in tray_counts.values():
        if v > 0:
            total += v
            distinct += 1
            if v == 2:
                pairs += 1
    singletons = distinct - pairs
    t_c = tray_counts.get(kind, 0)
    if t_c == 0:
        return total + 1, distinct + 1, pairs, singletons + 1
    if t_c == 1:
        return total + 1, distinct, pairs + 1, singletons - 1
    return total - 2, distinct - 1, pairs - 1, singletons


def _has_next_legal_continuation(cards, tray_counts, hints, pick_idx, dag=None):
    """Return False when move hits tray==6 with zero L0 or direct L1 pair completions."""
    kind = cards[pick_idx]["kind"]
    after_total, after_dist, _, _ = _after_tray_stats(tray_counts, kind)
    if after_total >= 7 or after_dist >= 6:
        return False
    if after_total <= 5:
        return True
    # after_total == 6: need either another L0 card or an unlocked L1 child (unknown_blockers==0) at count==2.
    after_tray = dict(tray_counts)
    t_c = after_tray.get(kind, 0)
    if t_c == 2:
        del after_tray[kind]
    else:
        after_tray[kind] = t_c + 1
    for j, c in enumerate(cards):
        if j != pick_idx and after_tray.get(c["kind"], 0) == 2:
            return True
    for h in hints:
        if int(h.get("unknown_blockers", 0)) == 0:
            parents = h.get("parent_nodes")
            if parents is None:
                parents = h.get("blockers", ())
            if list(parents) == [pick_idx] and after_tray.get(h["kind"], 0) == 2:
                return True
    # If picking the last card on board and zero dark tiles exist beneath, board is cleared.
    if len(cards) == 1 and not hints and float(cards[pick_idx].get("stack_depth", 0.0)) < 0.2 and int(cards[pick_idx].get("blind_pile_len", 0)) == 0:
        return True
    return False


def build_dag(cards, hints=()):
    """Build a unified 3D occlusion DAG over bright cards (layer 0) and dark hints (layer 1..12)."""
    positions = [*cards, *hints]
    n_cards = len(cards)
    n_total = len(positions)
    kinds = [tile["kind"] for tile in positions]
    layers = [0] * n_cards + [int(hint.get("layer", 1)) for hint in hints]
    confidences = [1.0] * n_cards + [float(hint.get("confidence", 0.85)) for hint in hints]
    covers = [float(tile.get("cover", 0.0)) for tile in positions]
    stack_depths = [float(tile.get("stack_depth", tile.get("cover", 0.0))) for tile in positions]
    unknown_blockers = [0] * n_cards + [int(hint.get("unknown_blockers", 0)) for hint in hints]

    parent_masks = [0] * n_total
    child_masks = [0] * n_total
    for offset, hint in enumerate(hints):
        node = n_cards + offset
        parents = hint.get("parent_nodes")
        if parents is None:
            parents = hint.get("blockers", ())
        mask = 0
        for parent in parents:
            if isinstance(parent, int) and 0 <= parent < n_total and parent != node:
                mask |= 1 << parent
                child_masks[parent] |= 1 << node
        parent_masks[node] = mask

    # Count unique reachable dark descendants per node for excavation leverage.
    descendant_masks = [0] * n_total
    for node in range(n_total - 1, -1, -1):
        children = child_masks[node]
        acc = children
        m = children
        while m:
            lsb = m & -m
            child = lsb.bit_length() - 1
            acc |= descendant_masks[child]
            m ^= lsb
        descendant_masks[node] = acc

    descendant_counts = [mask.bit_count() for mask in descendant_masks]
    return {
        "positions": positions,
        "n_cards": n_cards,
        "n_total": n_total,
        "kinds": kinds,
        "layers": layers,
        "confidences": confidences,
        "covers": covers,
        "stack_depths": stack_depths,
        "parent_masks": parent_masks,
        "child_masks": child_masks,
        "descendant_masks": descendant_masks,
        "descendant_counts": descendant_counts,
        "unknown_blockers": unknown_blockers,
    }


def _excavation_value(dag, node):
    depth = dag["stack_depths"][node]
    cover = dag["covers"][node]
    desc = dag["descendant_counts"][node]
    return depth * 0.45 + cover * 0.5 + desc * 0.85


def _format_plan_summary(path_len, triples_cleared, layers_reached, peak):
    layer_text = f"触达暗{layers_reached}层，" if layers_reached >= 2 else ""
    if triples_cleared >= 2 or layers_reached >= 2:
        return f"{path_len}步链式消除{triples_cleared}组（{layer_text}峰值{peak}）"
    return f"{path_len}步解锁暗牌清{triples_cleared}组（峰值{peak}）"


def _make_plan_entry(dag, path_indices, peak, triples_cleared, layers_reached,
                     final_tray_total, start_tray_of_first, excavation, is_chained,
                     chain_indices=None):
    positions = dag["positions"]
    path = [positions[idx] for idx in path_indices]
    chain_path = [positions[idx] for idx in (chain_indices or path_indices)]
    quality = (
        -triples_cleared if is_chained else len(path_indices),
        len(path_indices) if is_chained else -start_tray_of_first,
        final_tray_total,
        peak,
    )
    return {
        "quality": quality,
        "path": path,
        "chain_path": chain_path,
        "peak": peak,
        "triples_cleared": triples_cleared,
        "layers_reached": layers_reached,
        "is_chained": is_chained,
        "excavation": round(excavation, 3),
        "summary": _format_plan_summary(len(chain_path), triples_cleared, layers_reached, peak),
    }


def plan_chains(cards, tray, hints=(), max_depth=12, beam_width=72):
    """Beam-search multi-step chained DAG planner over bright + Layer-1/Layer-2 dark tiles."""
    if not cards:
        return {}, {}
    dag = build_dag(cards, hints)
    n_cards = dag["n_cards"]
    n_total = dag["n_total"]
    kinds = dag["kinds"]
    layers = dag["layers"]
    confidences = dag["confidences"]
    parent_masks = dag["parent_masks"]
    child_masks = dag["child_masks"]

    start_tray_tuple = _tray_to_tuple(tray)
    start_tray_total = sum(v for _, v in start_tray_tuple)
    if start_tray_total >= 7:
        return {}, {}

    unknown_blockers = dag["unknown_blockers"]
    probabilistic_nodes = {
        n_cards + i for i, h in enumerate(hints)
        if h.get("certainty_tier") == "probabilistic"
    }

    known_counts = Counter(tray)
    for k in kinds:
        known_counts[k] += 1
    useful_nodes = [
        node for node in range(n_total)
        if unknown_blockers[node] == 0
        and node not in probabilistic_nodes
        and (child_masks[node] != 0 or known_counts[kinds[node]] >= 3)
    ]

    # Beam item:
    # (heuristic, removed_mask, tray_tuple, tray_total, path_tuple, peak, triples, max_layer, dark_used, min_conf, excav)
    beam = [(0.0, 0, start_tray_tuple, start_tray_total, (), start_tray_total, 0, 0, 0, 1.0, 0.0)]
    visited = {}

    best_direct = {}   # first_card -> (rank_tuple, plan_dict) for compact single-triple L1 unlocks
    best_chained = {}  # first_card -> (rank_tuple, plan_dict) for best multi-triple / L2 chains

    for depth in range(1, max_depth + 1):
        next_beam = []
        for (_, removed_mask, tray_tuple, tray_total, path, peak,
             triples, max_layer, dark_used, min_conf, excav) in beam:
            tray_dict = dict(tray_tuple)
            # Determine available useful nodes whose parents are all removed.
            available = []
            for node in useful_nodes:
                bit = 1 << node
                if removed_mask & bit:
                    continue
                if parent_masks[node] & ~removed_mask:
                    continue
                if depth == 1 and node >= n_cards:
                    continue
                available.append(node)

            if not available:
                continue

            for node in available:
                kind = kinds[node]
                new_tray_tuple, new_tray_total, cleared = _add_card_tuple(tray_tuple, kind)
                if new_tray_total >= 7:
                    continue
                new_removed = removed_mask | (1 << node)
                new_peak = peak if peak >= new_tray_total else new_tray_total
                new_triples = triples + cleared
                node_layer = layers[node]
                new_max_layer = max_layer if max_layer >= node_layer else node_layer
                new_dark = dark_used + (1 if node >= n_cards else 0)
                new_conf = min(min_conf, confidences[node])
                new_excav = excav + _excavation_value(dag, node)
                new_path = path + (node,)
                first = new_path[0]

                # Record completed unlock/chain whenever a triple just completed.
                if cleared and (new_dark >= 1 or new_triples >= 2):
                    # Direct 1-triple L1 unlock (compact prefix compatible with existing unlock behavior).
                    if new_triples == 1 and new_dark >= 1 and new_max_layer == 1 and len(new_path) <= 5:
                        target_kind_in_tray = tray.get(kind, 0)
                        direct_rank = (len(new_path), -target_kind_in_tray, new_tray_total, new_peak, -new_excav)
                        prev = best_direct.get(first)
                        if prev is None or direct_rank < prev[0]:
                            entry = _make_plan_entry(
                                dag, new_path, new_peak, 1, 1, new_tray_total,
                                target_kind_in_tray, new_excav, is_chained=False,
                            )
                            best_direct[first] = (direct_rank, entry)

                    # Full multi-step chain (multi-triple OR Layer-2 dark-on-dark unlock).
                    if new_triples >= 2 or new_max_layer >= 2 or (new_dark >= 1 and len(new_path) > 5):
                        chain_rank = (
                            0 if new_peak <= 5 else 1,
                            -new_triples,
                            new_peak,
                            new_tray_total,
                            len(new_path),
                            -new_max_layer,
                            -new_excav,
                        )
                        prev_c = best_chained.get(first)
                        if prev_c is None or chain_rank < prev_c[0]:
                            entry = _make_plan_entry(
                                dag, new_path, new_peak, new_triples, new_max_layer,
                                new_tray_total, tray.get(kind, 0), new_excav, is_chained=True,
                            )
                            best_chained[first] = (chain_rank, entry)

                # Compute heuristic score for beam pruning.
                singletons = sum(1 for _, cnt in new_tray_tuple if cnt == 1)
                pairs = sum(1 for _, cnt in new_tray_tuple if cnt == 2)
                unlocked_children = (child_masks[node] & ~new_removed).bit_count()
                peak_penalty = (max(0, new_peak - 4) ** 2) * 14.0
                # Reserve-buffer principle: slightly penalize burning shallow cards when deep ones exist.
                shallow_penalty = 1.5 if (node < n_cards and dag["stack_depths"][node] < 0.25 and not cleared) else 0.0
                # Synergy bonus if the picked card matches an existing pair/single in tray.
                synergy = 14.0 if tray_dict.get(kind, 0) == 2 else (5.0 if tray_dict.get(kind, 0) == 1 else 0.0)
                heuristic = (
                    new_triples * 130.0
                    + (start_tray_total - new_tray_total) * 26.0
                    + new_dark * 12.0 * new_conf
                    + new_max_layer * 8.0
                    + new_excav * 6.5
                    + unlocked_children * 7.0
                    + pairs * 5.0
                    + synergy
                    - singletons * 6.5
                    - peak_penalty
                    - shallow_penalty
                    - depth * 1.5
                )

                # Key transposition table per starting move so distinct first moves never prune each other.
                state_key = (first, new_removed, new_tray_tuple)
                prev_state = visited.get(state_key)
                if prev_state is not None:
                    prev_triples, prev_peak, prev_h = prev_state
                    if (new_triples < prev_triples
                            or (new_triples == prev_triples and new_peak > prev_peak)
                            or (new_triples == prev_triples and new_peak == prev_peak and heuristic <= prev_h)):
                        continue
                visited[state_key] = (new_triples, new_peak, heuristic)
                next_beam.append((
                    heuristic, new_removed, new_tray_tuple, new_tray_total, new_path,
                    new_peak, new_triples, new_max_layer, new_dark, new_conf, new_excav,
                ))

        if not next_beam:
            break
        next_beam.sort(key=lambda item: item[0], reverse=True)
        # Keep diversity across first moves so no single branch starves the beam.
        if len(next_beam) > beam_width:
            selected = []
            per_first = Counter()
            cap = max(8, beam_width // max(1, min(len(cards), 6)))
            overflow = []
            for item in next_beam:
                first = item[4][0]
                if per_first[first] < cap:
                    selected.append(item)
                    per_first[first] += 1
                    if len(selected) >= beam_width:
                        break
                else:
                    overflow.append(item)
            if len(selected) < beam_width:
                selected.extend(overflow[:beam_width - len(selected)])
            beam = selected
        else:
            beam = next_beam

    direct_out = {first: entry for first, (_, entry) in best_direct.items()}
    chained_out = {first: entry for first, (_, entry) in best_chained.items()}
    return direct_out, chained_out


def unlock_paths(cards, tray, hints, max_depth=12, beam_width=72):
    """Return best unlock/chain plan per starting bright card index (backwards-compatible shape)."""
    if not hints:
        return {}
    direct_plans, chained_plans = plan_chains(cards, tray, hints, max_depth=max_depth, beam_width=beam_width)
    merged = {}
    all_firsts = set(direct_plans) | set(chained_plans)
    for first in all_firsts:
        direct = direct_plans.get(first)
        chained = chained_plans.get(first)
        if direct and chained:
            # Keep the compact direct unlock path/peak/quality for backwards compatibility,
            # while enriching it with multi-triple / L2 chain telemetry from plan_chains!
            merged[first] = {
                **direct,
                "triples_cleared": max(direct["triples_cleared"], chained["triples_cleared"]),
                "layers_reached": max(direct["layers_reached"], chained["layers_reached"]),
                "chain_path": chained["chain_path"],
                "chain_peak": chained["peak"],
                "summary": chained["summary"],
            }
        elif direct:
            merged[first] = direct
        else:
            merged[first] = chained
    return merged


def rollout(cards, tray, first, prior, seed, horizon=7, hints=(), _dag=None, _all_kinds=None):
    """DAG-aware strategic belief-state Monte Carlo rollout."""
    rng = Random(seed)
    dag = build_dag(cards, hints) if _dag is None else _dag
    n_cards = dag["n_cards"]
    n_total = dag["n_total"]
    kinds = dag["kinds"]
    parent_masks = dag["parent_masks"]
    child_masks = dag["child_masks"]
    confidences = dag["confidences"]
    covers = dag["covers"]
    stack_depths = dag["stack_depths"]

    # Visible items: (node_index_or_-1, kind, cover, stack_depth, child_mask)
    visible = [
        (i, kinds[i], covers[i], stack_depths[i], child_masks[i])
        for i in range(n_cards)
    ]
    pending_dark = [d for d in range(n_cards, n_total)]
    removed_mask = 0
    tray_counts = {k: v for k, v in tray.items() if v > 0}
    total_tray = sum(tray_counts.values())

    if _all_kinds is None:
        all_kinds = sorted(set(kinds) | set(tray_counts.keys()))
        next_new = (max(all_kinds) + 1) if all_kinds else 0
        all_kinds.extend(range(next_new, next_new + 3))
    else:
        all_kinds = _all_kinds
    n_all_kinds = len(all_kinds)
    rng_random = rng.random

    picked = first
    for step in range(horizon):
        node_idx, kind, cover, s_depth, _ = visible.pop(picked)
        if node_idx >= 0:
            removed_mask |= 1 << node_idx
        c = tray_counts.get(kind, 0) + 1
        if c == 3:
            del tray_counts[kind]
            total_tray -= 2
        else:
            tray_counts[kind] = c
            total_tray += 1
        if total_tray >= 7 or len(tray_counts) >= 6:
            return False

        # Reveal any dark DAG nodes whose parents are now all removed.
        revealed_any = False
        if pending_dark and node_idx >= 0:
            still_pending = []
            for d in pending_dark:
                if (parent_masks[d] & ~removed_mask) == 0:
                    revealed_any = True
                    if rng_random() < confidences[d]:
                        visible.append((d, kinds[d], covers[d], stack_depths[d], child_masks[d]))
                else:
                    still_pending.append(d)
            pending_dark = still_pending

        # Unknown tile reveal calibrated by cover and structural stack depth.
        p_reveal = min(0.92, prior + 0.35 * cover + 0.08 * min(4.0, s_depth))
        if not revealed_any and rng_random() < p_reveal:
            visible.append((-1, all_kinds[int(rng_random() * n_all_kinds)], 0.25, max(0.0, s_depth - 1.0), 0))
            if s_depth >= 3.2 and rng_random() < 0.25:
                visible.append((-1, all_kinds[int(rng_random() * n_all_kinds)], 0.2, max(0.0, s_depth - 2.0), 0))

        if not visible:
            return total_tray == 0

        if step + 1 < horizon:
            vis_counts = {}
            for item in visible:
                k_v = item[1]
                vis_counts[k_v] = vis_counts.get(k_v, 0) + 1
            best_i = 0
            best_key = None
            has_pending = bool(pending_dark)
            pending_set = set(pending_dark) if has_pending else None
            for i, (n_i, k_i, cov_i, dep_i, ch_i) in enumerate(visible):
                t_cnt = tray_counts.get(k_i, 0)
                after, after_dist, after_pairs, _ = _after_tray_stats(tray_counts, k_i)
                if after >= 7 or after_dist >= 6:
                    key = (-1, 0, 0, 0, 0, 0.0, rng_random())
                else:
                    completes_now = 1 if t_cnt == 2 else 0
                    not_danger5 = 0 if (after_dist == 5 and after_pairs == 0) else 1
                    v_cnt = vis_counts[k_i]
                    can_triple = 1 if (v_cnt + t_cnt >= 3 and total_tray - t_cnt <= 4) else 0
                    dark_synergy = 0
                    if ch_i and has_pending and n_i >= 0:
                        m = ch_i
                        next_removed = removed_mask | (1 << n_i)
                        while m:
                            lsb = m & -m
                            child = lsb.bit_length() - 1
                            if child in pending_set and (parent_masks[child] & ~next_removed) == 0:
                                ck = kinds[child]
                                if tray_counts.get(ck, 0) >= 1 or vis_counts.get(ck, 0) >= 2:
                                    dark_synergy = 2
                                    break
                                dark_synergy = 1
                            m ^= lsb
                    pair_match = 1 if (t_cnt == 1 or (v_cnt >= 2 and total_tray <= 4)) else 0
                    dig_bonus = (dep_i * 0.25 + cov_i * 0.35) if total_tray <= 4 else 0.0
                    key = (
                        completes_now,
                        not_danger5,
                        can_triple,
                        dark_synergy,
                        pair_match,
                        t_cnt + dig_bonus,
                        rng_random() * 0.08,
                    )
                if best_key is None or key > best_key:
                    best_key = key
                    best_i = i
            picked = best_i
    return True


def _build_mod3_unknown_pool(cards, tray, hints, rng, extra_slots):
    """Sample a mod-3 consistent hidden tile pool for determinized belief worlds."""
    observed = Counter({kind: count for kind, count in tray.items() if count > 0})
    for card in cards:
        observed[card["kind"]] += 1
    for hint in hints:
        if hint.get("confidence", 0.85) >= 0.65:
            observed[hint["kind"]] += 1

    pool = []
    for kind, cnt in observed.items():
        rem = (3 - (cnt % 3)) % 3
        pool.extend([kind] * rem)

    known_kinds = sorted(observed.keys())
    next_kind = (max(known_kinds) + 1) if known_kinds else 0
    candidate_kinds = [*known_kinds, next_kind] if len(known_kinds) >= 6 else [*known_kinds, next_kind, next_kind + 1, next_kind + 2]
    while len(pool) < extra_slots:
        k = rng.choice(candidate_kinds)
        pool.extend((k, k, k))
    rng.shuffle(pool)
    return pool


class SampledLayout(list):
    """Nodes, measured blind queues and inventory without an observed placement."""

    def __init__(self, nodes, unplaced_kinds, blind_chains):
        super().__init__(nodes)
        self.unplaced_kinds = unplaced_kinds
        self.blind_chains = blind_chains

    @property
    def unplaced(self):
        return len(self.unplaced_kinds)


def _sample_determinized_world(cards, tray, hints, blind_piles, dag, rng):
    """Sample labels over estimated geometry while keeping measured piles fixed."""
    n_cards = dag["n_cards"]
    if not n_cards:
        return []
    n_total = dag["n_total"]
    kinds = dag["kinds"]
    parent_masks = dag["parent_masks"]
    covers = dag["covers"]
    stack_depths = dag["stack_depths"]
    unknown_blockers = dag["unknown_blockers"]

    blind_by_card = {i: int(card.get("blind_pile_len", 0)) for i, card in enumerate(cards)}
    for pile in blind_piles:
        index = pile.get("card_index")
        if isinstance(index, int) and 0 <= index < n_cards:
            blind_by_card[index] = max(blind_by_card[index], int(pile.get("count", 0)))

    world = [[kinds[i], covers[i], stack_depths[i], 0, 0, i] for i in range(n_cards)]
    unassigned = []
    known_hints = []
    for node in range(n_cards, n_total):
        options = hints[node - n_cards].get("kind_options")
        if options:
            draw = rng.random()
            kind = None
            for option in options:
                draw -= option["probability"]
                if draw < 0:
                    kind = option["kind"]
                    break
        else:
            kind = kinds[node] if rng.random() < dag["confidences"][node] else None
        if kind is None:
            unassigned.append(node)
        else:
            known_hints.append({"kind": kind})
        world.append([kind, covers[node], stack_depths[node], 0, 0, -1])

    def append_unknown(parent_mask, below=0, blind_below=0):
        index = len(world)
        world.append([None, 0.35 if below else 0.05, float(below) * 0.45,
                      parent_mask, blind_below, -1])
        unassigned.append(index)
        return index

    for node in range(n_cards, n_total):
        parents = parent_masks[node] & ((1 << node) - 1)
        if not parents:
            point = dag["positions"][node]
            anchor = min(range(n_cards), key=lambda index: (
                abs(cards[index].get("x", 0) - point.get("x", 0))
                + abs(cards[index].get("y", 0) - point.get("y", 0))
            ))
            parents = 1 << anchor
        for depth in reversed(range(min(6, unknown_blockers[node]))):
            parents = 1 << append_unknown(parents, below=depth)
        world[node][3] = parents

    blind_chains = {}
    for index, card in enumerate(cards):
        blind = blind_by_card[index]
        descendant_mask = dag["descendant_masks"][index]
        descendants = [node for node in range(n_cards, n_total) if descendant_mask & (1 << node)]
        gaps = sum(min(6, unknown_blockers[node]) for node in descendants)
        estimated = round(float(card.get("stack_depth", 0.0)) * 1.1) - len(descendants) - gaps
        depth = blind if blind else min(10, max(0, estimated))
        anchor = max(descendants, key=lambda node: dag["layers"][node]) if descendants and not blind else index
        start = len(world)
        for below in reversed(range(depth)):
            anchor = append_unknown(1 << anchor, below, below if blind else 0)
        if blind:
            blind_chains[index] = list(range(start, len(world)))

    pool = _build_mod3_unknown_pool(cards, tray, known_hints, rng, len(unassigned))
    # If mod-3 completion requires more tiles than currently estimated and non-blind center stacks exist
    # with structural depth, attach the deficit tiles beneath those center stacks (never extending measured blind piles),
    # weighted stochastically by actual stack_depth & cover so array index order NEVER biases world sampling!
    if len(pool) > len(unassigned) and n_cards >= 4:
        non_blind_anchors = [
            index for index, card in enumerate(cards)
            if blind_by_card[index] == 0 and (
                float(card.get("stack_depth", 0.0)) >= 0.4
                or float(card.get("cover", 0.0)) >= 0.15
            )
        ]
        if non_blind_anchors:
            # Find deepest current tail under each non-blind anchor so we append underneath the stack.
            tails = []
            for a_idx in non_blind_anchors:
                cur = a_idx
                depth_seen = 0
                for node_i in range(n_cards, len(world)):
                    if world[node_i][3] == (1 << cur):
                        cur = node_i
                        depth_seen += 1
                weight = max(0.25, float(cards[a_idx].get("stack_depth", 0.0)) * 0.7 + float(cards[a_idx].get("cover", 0.0)) * 1.5)
                tails.append([cur, depth_seen, weight])
            deficit = len(pool) - len(unassigned)
            for k_def in range(deficit):
                # Prefer shallower tails with higher visual stack_depth/cover, sampled stochastically per world.
                min_d = min(t[1] for t in tails)
                eligible = [t for t in tails if t[1] <= min_d + 1]
                weights_t = [t[2] / (1.0 + 0.65 * (t[1] - min_d)) for t in eligible]
                picked = rng.choices(eligible, weights=weights_t, k=1)[0]
                parent_node = picked[0]
                new_node = append_unknown(1 << parent_node, below=max(0, deficit - k_def - 1), blind_below=0)
                picked[0] = new_node
                picked[1] += 1
    for index, kind in zip(unassigned, pool):
        world[index][0] = kind
    return SampledLayout(world, pool[len(unassigned):], blind_chains)


def _build_world_graph(world_nodes, removed=0):
    n = len(world_nodes)
    children_by_parent = [[] for _ in range(n)]
    exposed = []
    for i, node in enumerate(world_nodes):
        pm = node[3]
        if pm < 0:
            continue
        if not (removed & (1 << i)) and (pm & ~removed) == 0:
            exposed.append(i)
        if pm > 0:
            m = pm
            while m:
                lsb = m & -m
                p = lsb.bit_length() - 1
                if p < n:
                    children_by_parent[p].append(i)
                m ^= lsb
    return exposed, children_by_parent


def _solve_world_exact(world_nodes, tray_counts, removed=0, exposed=None, children_by_parent=None, max_states=600):
    """SheepSolver-style memoized backtracking with dead-state pruning & symmetry reduction."""
    n = len(world_nodes)
    if exposed is None or children_by_parent is None:
        exposed, children_by_parent = _build_world_graph(world_nodes, removed=removed)
    init_tray = {k: v for k, v in tray_counts.items() if v > 0}
    init_total = sum(init_tray.values())
    if init_total >= 7 or len(init_tray) >= 6:
        return None, True
    if not exposed:
        return ([], True) if init_total == 0 else (None, True)

    # Check reachability & mod-3 parity over all reachable unremoved nodes.
    reachable = set(exposed)
    stack = list(exposed)
    while stack:
        cur = stack.pop()
        for ch in children_by_parent[cur]:
            if ch not in reachable and not (removed & (1 << ch)) and world_nodes[ch][3] >= 0:
                reachable.add(ch)
                stack.append(ch)
    parity = dict(init_tray)
    for nid in reachable:
        k = world_nodes[nid][0]
        parity[k] = parity.get(k, 0) + 1
    if any(cnt % 3 != 0 for cnt in parity.values()):
        return None, True

    dead_memo = set()
    states = 0

    def dfs(cur_exposed, cur_tray, cur_total, cur_removed):
        nonlocal states
        if not cur_exposed:
            return ([], True) if cur_total == 0 else (None, True)
        if cur_total >= 7 or len(cur_tray) >= 6:
            return None, True
        state_key = (cur_removed, tuple(sorted(cur_tray.items())))
        if state_key in dead_memo:
            return None, True
        states += 1
        if states > max_states:
            return None, False

        vis_counts = {}
        for idx in cur_exposed:
            k = world_nodes[idx][0]
            vis_counts[k] = vis_counts.get(k, 0) + 1

        candidates = []
        seen_leaf_kinds = set()
        for idx in cur_exposed:
            node = world_nodes[idx]
            k = node[0]
            has_unremoved_ch = any(not (cur_removed & (1 << ch)) for ch in children_by_parent[idx])
            if not has_unremoved_ch:
                if k in seen_leaf_kinds:
                    continue
                seen_leaf_kinds.add(k)
            after, after_dist, after_pairs, _ = _after_tray_stats(cur_tray, k)
            if after >= 7 or after_dist >= 6:
                continue
            t_c = cur_tray.get(k, 0)
            comp_now = 1 if t_c == 2 else 0
            not_danger5 = 0 if (after_dist == 5 and after_pairs == 0) else 1
            unlocks = sum(
                1 for ch in children_by_parent[idx]
                if not (cur_removed & (1 << ch)) and (world_nodes[ch][3] & ~(cur_removed | (1 << idx))) == 0
            )
            prio = (
                comp_now,
                not_danger5,
                1 if t_c == 1 else 0,
                1 if unlocks > 0 else 0,
                1 if vis_counts[k] >= 2 else 0,
                node[2] + node[4] * 0.45,
                unlocks,
            )
            candidates.append((prio, idx, k, t_c))

        if not candidates:
            dead_memo.add(state_key)
            return None, True

        candidates.sort(key=lambda item: item[0], reverse=True)
        all_exhausted = True
        for _, idx, k, t_c in candidates:
            next_tray = dict(cur_tray)
            if t_c == 2:
                del next_tray[k]
                next_total = cur_total - 2
            else:
                next_tray[k] = t_c + 1
                next_total = cur_total + 1
            next_removed = cur_removed | (1 << idx)
            next_exposed = [e for e in cur_exposed if e != idx]
            for ch in children_by_parent[idx]:
                if not (next_removed & (1 << ch)) and world_nodes[ch][3] >= 0:
                    if (world_nodes[ch][3] & ~next_removed) == 0:
                        next_exposed.append(ch)
            sol, sub_exhausted = dfs(next_exposed, next_tray, next_total, next_removed)
            if sol is not None:
                return [idx] + sol, True
            if not sub_exhausted:
                all_exhausted = False
                break
        if all_exhausted:
            dead_memo.add(state_key)
        return None, all_exhausted

    return dfs(exposed, init_tray, init_total, removed)


def solve_endgame(cards, tray, hints=(), blind_piles=(), max_states=15000):
    """Solve the recognized DAG exactly if no known missing blockers are present."""
    if not cards or blind_piles or any(int(c.get("blind_pile_len", 0)) > 0 for c in cards):
        return None
    if len(cards) + len(hints) > 45:
        return None
    if any(float(hint.get("confidence", 0.0)) < 0.85
           or hint.get("certainty_tier") == "probabilistic"
           or int(hint.get("unknown_blockers", 0)) > 0 for hint in hints):
        return None

    dag = build_dag(cards, hints)
    n_cards = dag["n_cards"]
    n_total = dag["n_total"]
    kinds = dag["kinds"]
    parent_masks = dag["parent_masks"]
    covers = dag["covers"]
    stack_depths = dag["stack_depths"]

    tot = Counter({kind: count for kind, count in tray.items() if count > 0})
    for k in kinds:
        tot[k] += 1
    if not tot or any(cnt % 3 != 0 for cnt in tot.values()):
        return None

    world_nodes = [
        [kinds[i], covers[i], stack_depths[i], parent_masks[i], 0, i if i < n_cards else -1]
        for i in range(n_total)
    ]
    tray_counts = {k: v for k, v in tray.items() if v > 0}
    sol_path, _ = _solve_world_exact(world_nodes, tray_counts, max_states=max_states)
    if not sol_path:
        return None

    cur_tray = tray.copy()
    peak = cur_tray.total()
    triples_cleared = 0
    for nid in sol_path:
        prev_t = cur_tray.total()
        cur_tray = add_card(cur_tray, kinds[nid])
        cur_t = cur_tray.total()
        if cur_t >= 7:
            return None
        if cur_t > peak:
            peak = cur_t
        if cur_t < prev_t:
            triples_cleared += 1

    positions = dag["positions"]
    path_tiles = [positions[nid] for nid in sol_path]
    layers_reached = max((dag["layers"][nid] for nid in sol_path), default=0)
    excavation = round(sum(_excavation_value(dag, nid) for nid in sol_path), 3)
    first_idx = sol_path[0]
    unlock = {
        "quality": (-triples_cleared, len(sol_path), 0, peak),
        "path": path_tiles,
        "chain_path": path_tiles,
        "peak": peak,
        "triples_cleared": triples_cleared,
        "layers_reached": layers_reached,
        "is_chained": True,
        "excavation": excavation,
        "summary": f"按识别盘面 {len(sol_path)}步全清{triples_cleared}组（峰值{peak}）",
    }
    return {
        "card": cards[first_idx],
        "strategy": "endgame_exact",
        "modeled_score": 1.0,
        "ml_win_prob": 1.0,
        "unlock": unlock,
    }


def _simulate_world_from(world_nodes, tray, first_idx, horizon, model, memory_stats, rng,
                         _exposed=None, _children=None, exact_limit=42):
    """Run one fast H-step tactical rollout in a determinized world and score leaf state."""
    n = len(world_nodes)
    removed = 0
    tray_counts = {k: v for k, v in tray.items() if v > 0}
    total_tray = sum(tray_counts.values())
    triples_cleared = 0
    initial_blind = sum(node[4] for node in world_nodes if node[3] == 0)

    if _exposed is None or _children is None:
        exposed, children_by_parent = _build_world_graph(world_nodes, removed=0)
    else:
        exposed = list(_exposed)
        children_by_parent = _children

    picked_node = first_idx
    for step in range(horizon):
        exposed.remove(picked_node)
        removed |= 1 << picked_node
        kind = world_nodes[picked_node][0]
        cnt = tray_counts.get(kind, 0) + 1
        if cnt == 3:
            del tray_counts[kind]
            total_tray -= 2
            triples_cleared += 1
        else:
            tray_counts[kind] = cnt
            total_tray += 1

        if total_tray >= 7 or len(tray_counts) >= 6:
            return 0.0, False, triples_cleared

        for ch in children_by_parent[picked_node]:
            if (world_nodes[ch][3] & ~removed) == 0:
                exposed.append(ch)

        if not exposed:
            return (1.0 if total_tray == 0 else 0.0), (total_tray == 0), triples_cleared

        if step == 0 and n <= exact_limit:
            sol, exhausted = _solve_world_exact(
                world_nodes, tray_counts, removed=removed,
                exposed=list(exposed), children_by_parent=children_by_parent, max_states=300,
            )
            if sol is not None:
                rem_triples = (len(sol) + total_tray) // 3
                return 1.0, True, triples_cleared + rem_triples
            if exhausted and n <= 30:
                return 0.0, False, triples_cleared

        if step + 1 < horizon:
            vis_counts = {}
            for idx in exposed:
                k = world_nodes[idx][0]
                vis_counts[k] = vis_counts.get(k, 0) + 1
            max_dep = max((world_nodes[idx][2] + world_nodes[idx][4] * 0.45 for idx in exposed), default=0.0)
            best_idx = -1
            best_score = None
            for idx in exposed:
                k, cov, dep, _, bl, _ = world_nodes[idx]
                t_c = tray_counts.get(k, 0)
                after, after_dist, after_pairs, _ = _after_tray_stats(tray_counts, k)
                if after >= 7 or after_dist >= 6:
                    continue
                vc = vis_counts[k]
                comp_now = 1 if t_c == 2 else 0
                not_danger5 = 0 if (after_dist == 5 and after_pairs == 0) else 1
                can_triple = 1 if (vc + t_c >= 3 and total_tray - t_c <= 4) else 0
                pair = 1 if (t_c == 1 or (vc >= 2 and total_tray <= 4)) else 0
                # Check immediate child synergy
                ch_syn = 0
                for ch in children_by_parent[idx]:
                    if (world_nodes[ch][3] & ~(removed | (1 << idx))) == 0:
                        ck = world_nodes[ch][0]
                        if tray_counts.get(ck, 0) >= 1 or vis_counts.get(ck, 0) >= 2:
                            ch_syn = 1
                            break
                eff_h = dep + bl * 0.45
                level_top = 0.12 if (max_dep >= 1.5 and max_dep - eff_h <= 0.6 and total_tray <= 4) else 0.0
                dig = ((dep * 0.28 + min(6, bl) * 0.20 + cov * 0.25) if total_tray <= 4 else (dep * 0.08)) + level_top
                sc = (
                    comp_now,
                    not_danger5,
                    can_triple,
                    ch_syn,
                    pair,
                    t_c + dig + rng.random() * 0.04,
                )
                if best_score is None or sc > best_score:
                    best_score = sc
                    best_idx = idx
            if best_idx < 0:
                return 0.0, False, triples_cleared
            picked_node = best_idx

    # Alive at horizon: evaluate leaf state with PolicyValueNet if available + tactical health.
    pairs = sum(1 for v in tray_counts.values() if v == 2)
    singletons = sum(1 for v in tray_counts.values() if v == 1)
    leaf_blind = sum(world_nodes[i][4] for i in exposed)
    blind_progress = max(0.0, (initial_blind - leaf_blind) / max(1, initial_blind)) if initial_blind > 0 else 0.0
    tactical_val = min(
        0.96,
        max(
            0.05,
            0.42
            + (6 - total_tray) * 0.065
            + pairs * 0.07
            - singletons * 0.045
            + triples_cleared * 0.08
            + blind_progress * 0.08,
        ),
    )

    if model is not None:
        leaf_cards = [
            {
                "x": 600,
                "y": 400,
                "kind": world_nodes[i][0],
                "cover": world_nodes[i][1],
                "stack_depth": world_nodes[i][2],
                "blind_pile_len": world_nodes[i][4],
            }
            for i in exposed
        ]
        leaf_tray = Counter(tray_counts)
        _, _, v_leaf = model.predict(leaf_cards, leaf_tray, (), memory_stats, ())
        model_iters = int(model.metadata.get("iterations", 0))
        leaf_w = min(0.16, 0.05 + 0.025 * model_iters)
        val = leaf_w * float(v_leaf) + (1.0 - leaf_w) * tactical_val
    else:
        val = tactical_val
    return float(val), True, triples_cleared


def belief_search(cards, tray, hints=(), blind_piles=(), memory_stats=None, chains=None,
                  model=None, worlds=8, shortlist_k=8, horizon=14, seed=0):
    """Neural-guided mod-3 determinized belief-state lookahead search."""
    n_cards = len(cards)
    if n_cards == 0:
        return {"candidates": {}, "pi_search": [], "v_search": 0.5, "v_model": 0.5, "model_loaded": bool(model)}

    legal = [i for i, card in enumerate(cards) if add_card(tray, card["kind"]).total() < 7]
    if not legal:
        return {"candidates": {}, "pi_search": [0.0] * n_cards, "v_search": 0.0, "v_model": 0.0, "model_loaded": bool(model)}

    tray_counts = {k: v for k, v in tray.items() if v > 0}
    non_fatal = [i for i in legal if _after_tray_stats(tray_counts, cards[i]["kind"])[1] < 6]
    pool_legal = non_fatal if non_fatal else legal
    has_non_danger5 = any(
        (_after_tray_stats(tray_counts, cards[i]["kind"])[1] < 5 or _after_tray_stats(tray_counts, cards[i]["kind"])[2] > 0)
        for i in pool_legal
    )

    dag = build_dag(cards, hints)
    chains = unlock_paths(cards, tray, hints, max_depth=10, beam_width=40) if chains is None else chains

    if model is not None:
        pi_probs, q_probs, v_model = model.predict(
            cards, tray, hints=hints, memory_stats=memory_stats, blind_piles=blind_piles, chains=chains
        )
    else:
        pi_probs = np.zeros(n_cards, dtype=np.float32)
        for i in pool_legal:
            pi_probs[i] = 1.0 / len(pool_legal)
        q_probs = np.full(n_cards, 0.5, dtype=np.float32)
        v_model = 0.5

    # Build diverse shortlist prioritizing non-fatal moves (`after_distinct < 6`).
    vis_counts = Counter(card["kind"] for card in cards)
    tray_total = tray.total()
    shortlist = []
    seen_short = set()
    for i in pool_legal:
        if tray.get(cards[i]["kind"], 0) == 2 and i not in seen_short:
            shortlist.append(i)
            seen_short.add(i)
            if len(shortlist) >= 2:
                break
    for i in pool_legal:
        if tray.get(cards[i]["kind"], 0) == 1 and i not in seen_short:
            shortlist.append(i)
            seen_short.add(i)
            if len(shortlist) >= 4:
                break
    for i in sorted(
        pool_legal,
        key=lambda idx: (
            vis_counts[cards[idx]["kind"]] + tray.get(cards[idx]["kind"], 0) >= 3
            and tray_total - tray.get(cards[idx]["kind"], 0) <= 4,
            tray.get(cards[idx]["kind"], 0),
            cards[idx].get("stack_depth", 0.0),
        ),
        reverse=True,
    ):
        if vis_counts[cards[i]["kind"]] + tray.get(cards[i]["kind"], 0) >= 3 and tray_total - tray.get(cards[i]["kind"], 0) <= 4:
            if i not in seen_short:
                shortlist.append(i)
                seen_short.add(i)
                if len(shortlist) >= 5:
                    break
    for i in sorted(chains.keys(), key=lambda idx: (chains[idx]["peak"] > 5, -chains[idx]["triples_cleared"], chains[idx]["quality"])):
        if i in pool_legal and i not in seen_short:
            shortlist.append(i)
            seen_short.add(i)
            if len(shortlist) >= 6:
                break
    tactical_ranked = sorted(
        pool_legal,
        key=lambda i: (
            tray.get(cards[i]["kind"], 0),
            cards[i].get("stack_depth", 0.0) + cards[i].get("blind_pile_len", 0) * 0.45,
            dag["descendant_counts"][i],
        ),
        reverse=True,
    )
    for i in tactical_ranked[:3]:
        if i not in seen_short and len(shortlist) < shortlist_k:
            shortlist.append(i)
            seen_short.add(i)
    if model is not None:
        neural_ranked = sorted(pool_legal, key=lambda i: 0.55 * float(pi_probs[i]) + 0.45 * float(q_probs[i]), reverse=True)
        for i in neural_ranked:
            if i not in seen_short and len(shortlist) < shortlist_k:
                shortlist.append(i)
                seen_short.add(i)
    for i in tactical_ranked:
        if i not in seen_short and len(shortlist) < shortlist_k:
            shortlist.append(i)
            seen_short.add(i)

    rng = Random(seed)
    sampled_worlds = [
        _sample_determinized_world(cards, tray, hints, blind_piles, dag, rng)
        for _ in range(worlds)
    ]
    world_graphs = [_build_world_graph(w, removed=0) for w in sampled_worlds]
    max_height = max((float(c.get("stack_depth", 0.0)) + int(c.get("blind_pile_len", 0)) * 0.45 for c in cards), default=0.0)

    cand_stats = {}
    model_iters = int(model.metadata.get("iterations", 0)) if model is not None else 0
    trained = model is not None and (model_iters >= 1 or model.metadata.get("episodes_trained", 0) >= 24)
    q_weight = min(0.28, 0.08 + 0.035 * model_iters) if trained else 0.0
    pi_weight = min(0.14, 0.04 + 0.02 * model_iters) if trained else 0.0
    next_legal_cache = {
        i: _has_next_legal_continuation(cards, tray_counts, hints, i, dag=dag)
        for i in legal
    }
    any_next_legal = any(next_legal_cache.values())

    for cand_idx in shortlist:
        _, after_dist, after_pairs, _ = _after_tray_stats(tray_counts, cards[cand_idx]["kind"])
        if after_dist >= 6 or not next_legal_cache.get(cand_idx, True):
            cand_stats[cand_idx] = {
                "search_score": 0.0,
                "survival": 0.0,
                "ml_win_prob": min(float(q_probs[cand_idx]), 0.04) if model is not None else 0.0,
                "policy_prob": float(round(float(pi_probs[cand_idx]), 4)) if not any_next_legal else 0.0,
            }
            continue
        total_val = 0.0
        survivals = 0
        for wi, (world_nodes, (w_exp, w_children)) in enumerate(zip(sampled_worlds, world_graphs)):
            roll_rng = Random(seed + 1009 * wi)
            val, alive, _ = _simulate_world_from(
                world_nodes, tray, cand_idx, horizon, model if trained else None, memory_stats, roll_rng,
                _exposed=w_exp, _children=w_children,
            )
            total_val += val
            if alive:
                survivals += 1
        search_val = total_val / max(1, worlds)
        surv_rate = survivals / max(1, worlds)
        core_val = 0.78 * search_val + 0.22 * surv_rate
        # Boost for verified deterministic multi-triple / safe-peak DAG unlock chains.
        plan = chains.get(cand_idx)
        chain_boost = 0.0
        if plan:
            if plan.get("peak", 6) <= 5 and surv_rate >= 0.15:
                chain_boost = min(0.14, 0.045 * plan.get("triples_cleared", 1))
            elif plan.get("peak", 6) == 6 and plan.get("triples_cleared", 1) >= 2 and surv_rate >= 0.4:
                chain_boost = min(0.08, 0.03 * plan.get("triples_cleared", 1))
        # SheepSolver level-top stack equalization + DI-sheep 5-singleton danger guard.
        eff_h = float(cards[cand_idx].get("stack_depth", 0.0)) + int(cards[cand_idx].get("blind_pile_len", 0)) * 0.45
        level_top_bonus = 0.025 if (tray_total <= 3 and max_height >= 1.5 and max_height - eff_h <= 0.6) else 0.0
        danger5_penalty = 0.18 if (has_non_danger5 and after_dist == 5 and after_pairs == 0) else 0.0
        pair_bonus = 0.015 if (tray_counts.get(cards[cand_idx]["kind"], 0) == 1 and tray_total >= 2) else 0.0
        pi_bonus = pi_weight * float(pi_probs[cand_idx]) if trained else 0.0
        blended = max(
            0.001,
            min(0.995, (1.0 - q_weight) * core_val + q_weight * float(q_probs[cand_idx]) + pi_bonus + chain_boost + level_top_bonus + pair_bonus - danger5_penalty),
        )
        cand_stats[cand_idx] = {
            "search_score": round(float(blended), 4),
            "survival": round(float(surv_rate), 4),
            "ml_win_prob": round(float(q_probs[cand_idx]) if model is not None else float(blended), 4),
            "policy_prob": round(float(pi_probs[cand_idx]), 4),
        }

    # Build improved search policy over all legal candidates (masking 6-distinct & 0-continuation moves).
    scores_arr = np.full(n_cards, -1e9, dtype=np.float32)
    any_non_fatal6 = any(_after_tray_stats(tray_counts, cards[i]["kind"])[1] < 6 for i in legal)
    for i in legal:
        _, a_dist, _, _ = _after_tray_stats(tray_counts, cards[i]["kind"])
        if (any_non_fatal6 and a_dist >= 6) or (any_next_legal and not next_legal_cache.get(i, True)):
            scores_arr[i] = -1e8
        elif i in cand_stats:
            scores_arr[i] = cand_stats[i]["search_score"] * 7.5
        else:
            scores_arr[i] = float(pi_probs[i]) * 2.0 - 2.0
    m = float(np.max(scores_arr))
    exp_s = np.where(scores_arr > -1e7, np.exp(np.clip(scores_arr - m, -40.0, 0.0)), 0.0)
    pi_search = (exp_s / max(float(exp_s.sum()), 1e-8)).tolist()
    v_search = max((row["search_score"] for row in cand_stats.values()), default=float(v_model))
    if not any_next_legal:
        v_search = min(float(v_search), 0.04)
        v_model = min(float(v_model), 0.04)

    return {
        "candidates": cand_stats,
        "pi_search": pi_search,
        "v_search": round(float(v_search), 4),
        "v_model": round(float(v_model), 4),
        "model_loaded": bool(model),
        "model_meta": model.metadata if model is not None else {},
    }


def simulation_scores(cards, tray, hints=(), trials=96, horizon=7, blind_piles=(),
                      memory_stats=None, paths=None, use_model=True):
    dag = build_dag(cards, hints)
    all_kinds = sorted(set(dag["kinds"]) | set(tray.keys()))
    next_new = (max(all_kinds) + 1) if all_kinds else 0
    all_kinds.extend(range(next_new, next_new + 3))
    model = get_model() if use_model else None
    pi_probs = q_probs = None
    if model is not None and cards:
        pi_probs, q_probs, _ = model.predict(
            cards, tray, hints=hints, memory_stats=memory_stats, blind_piles=blind_piles, chains=paths
        )

    scores = []
    tray_counts = {k: v for k, v in tray.items() if v > 0}
    for index, card in enumerate(cards):
        slots = add_card(tray, card["kind"]).total()
        if slots >= 7:
            continue
        has_cont = _has_next_legal_continuation(cards, tray_counts, hints, index, dag=dag)
        rates = [
            sum(rollout(cards, tray, index, prior, trial, horizon, hints, _dag=dag, _all_kinds=all_kinds)
                for trial in range(trials)) / trials
            for prior in (0.25, 0.55)
        ] if has_cont else [0.0, 0.0]
        excav = round(_excavation_value(dag, index), 3)
        row = {
            "index": index,
            "card": card,
            "rates": rates,
            "score": min(rates),
            "trials": trials,
            "horizon": horizon,
            "after_slots": slots,
            "excavation": excav,
        }
        if q_probs is not None:
            ml_w = round(float(q_probs[index]), 4)
            row["ml_win_prob"] = min(ml_w, 0.04) if not has_cont else ml_w
            row["policy_prob"] = round(float(pi_probs[index]), 4)
        scores.append(row)
    return sorted(
        scores,
        key=lambda row: (
            row["score"],
            row.get("ml_win_prob", 0.0),
            tray[row["card"]["kind"]],
            row["excavation"],
            row["card"].get("cover", 0),
        ),
        reverse=True,
    )


def choose_move(cards, tray, minimum=0.55, scores=None, hints=(), allow_unlock=False,
                paths=None, blind_piles=(), memory_stats=None, belief=None):
    counts = Counter(card["kind"] for card in cards)
    safe = [i for i, card in enumerate(cards) if add_card(tray, card["kind"]).total() < 7]
    if not safe:
        return None
    tray_counts = {k: v for k, v in tray.items() if v > 0}
    non_fatal = [i for i in safe if _after_tray_stats(tray_counts, cards[i]["kind"])[1] < 6]
    pool_safe = non_fatal if non_fatal else safe

    dag = build_dag(cards, hints) if hints else None
    resolved_paths = unlock_paths(cards, tray, hints) if (paths is None and hints) else (paths or {})

    # Exact endgame solver when uncertainty is absent and mod-3 parity holds.
    exact_move = solve_endgame(cards, tray, hints=hints, blind_piles=blind_piles)
    if exact_move is not None:
        return exact_move

    guaranteed = [
        i for i in pool_safe
        if counts[cards[i]["kind"]] + tray[cards[i]["kind"]] >= 3
        and tray.total() - tray[cards[i]["kind"]] <= 4
    ]
    if guaranteed:
        # Mid-triple stranding guard + Reserve-Buffer + deep-stack excavation preference:
        # 1. Finish kinds already occupying tray slots (`tray[k] == 2` then `1`) before opening `0`.
        # 2. Prefer cards that unlock dark tiles / sit atop deeper stacks / blind piles / higher cover.
        def triple_key(i):
            card = cards[i]
            kind = card["kind"]
            t_has = tray[kind]
            plan = resolved_paths.get(i)
            chain_bonus = plan["triples_cleared"] if (plan and plan["peak"] <= 5) else 0
            desc = dag["descendant_counts"][i] if dag else 0
            depth = float(card.get("stack_depth", card.get("cover", 0.0)))
            blind = int(card.get("blind_pile_len", 0))
            return (
                2 if t_has == 2 else (1 if t_has == 1 else 0),
                chain_bonus >= 2,
                (desc > 0 or blind >= 2),
                round(card.get("cover", 0.0) + 0.12 * min(5.0, depth) + 0.14 * min(10, blind), 3),
                counts[kind],
            )
        pick = max(guaranteed, key=triple_key)
        pick_card = cards[pick]
        same_kind_indices = [gi for gi in guaranteed if cards[gi]["kind"] == pick_card["kind"]]
        all_shallow = all(
            float(cards[gi].get("stack_depth", 0.0)) < 1.5
            and int(cards[gi].get("blind_pile_len", 0)) == 0
            and (dag is not None and dag["descendant_counts"][gi] == 0 or dag is None)
            for gi in same_kind_indices
        )
        # Reserve-Buffer check: if tray <= 2, >6 visible cards, and visible triple sits purely on shallow leaves,
        # prefer digging deep stacks or chains if belief_search confirms comparable/higher win probability.
        if (tray.total() <= 2 and len(cards) > 6 and tray[pick_card["kind"]] == 0
                and all_shallow and belief and belief.get("candidates")):
            c_stats = belief["candidates"]
            pick_b = c_stats.get(pick, {}).get("search_score", 0.0)
            deep_alts = [
                idx for idx, b_row in c_stats.items()
                if idx in pool_safe and idx != pick and b_row.get("survival", 0.0) >= 0.55
                and (
                    float(cards[idx].get("stack_depth", 0.0)) >= 1.5
                    or int(cards[idx].get("blind_pile_len", 0)) >= 1
                    or (dag is not None and dag["descendant_counts"][idx] >= 1)
                )
                and b_row.get("search_score", 0.0) >= pick_b
            ]
            if deep_alts:
                best_alt = max(deep_alts, key=lambda idx: c_stats[idx]["search_score"])
                alt_row = c_stats[best_alt]
                strat = "ml_policy" if belief.get("model_loaded") else "belief_mcts"
                out = {
                    "card": cards[best_alt],
                    "strategy": strat,
                    "modeled_score": alt_row["search_score"],
                    "ml_win_prob": alt_row["ml_win_prob"],
                }
                if best_alt in resolved_paths:
                    out["unlock"] = resolved_paths[best_alt]
                return out

        move = {"card": pick_card, "strategy": "visible_triple"}
        if pick in resolved_paths and resolved_paths[pick]["triples_cleared"] >= 2:
            move["unlock"] = resolved_paths[pick]
        return move

    if len(cards) == 1:
        return {"card": cards[0], "strategy": "forced"}

    rankings = simulation_scores(
        cards, tray, hints, blind_piles=blind_piles, memory_stats=memory_stats, paths=resolved_paths
    ) if scores is None else scores
    score_by_index = {row["index"]: row["score"] for row in rankings}

    if allow_unlock and resolved_paths:
        eligible_paths = [idx for idx in resolved_paths.keys() if idx in pool_safe] or list(resolved_paths.keys())
        best_idx = min(
            eligible_paths,
            key=lambda idx: (
                0 if resolved_paths[idx]["peak"] <= 5 else 1,
                0 if not resolved_paths[idx]["is_chained"] else (
                    -1 if resolved_paths[idx]["triples_cleared"] >= 2 and resolved_paths[idx]["peak"] <= 5 else 1
                ),
                -resolved_paths[idx]["triples_cleared"],
                resolved_paths[idx]["quality"],
                -score_by_index.get(idx, 0.0),
            ),
        )
        plan = resolved_paths[best_idx]
        strategy = "chained_unlock" if plan["is_chained"] else "observed_unlock"
        return {
            "card": cards[best_idx],
            "strategy": strategy,
            "modeled_score": score_by_index.get(best_idx, 0.0),
            "unlock": plan,
        }

    filtered_rankings = [r for r in rankings if r["index"] in pool_safe] or list(rankings)
    if not filtered_rankings or filtered_rankings[0]["score"] < minimum:
        return None
    best = filtered_rankings[0]
    move = {
        "card": best["card"],
        "strategy": "simulated_survival",
        "seven_step_score": round(best["score"], 4),
    }
    if "ml_win_prob" in best:
        move["ml_win_prob"] = best["ml_win_prob"]
    return move


def choose_recovery_move(cards, tray, hints, rankings, paths, scouts=1, blind_piles=(),
                         memory_stats=None, belief=None):
    """Select the strongest verified recovery move; never quit prematurely or commit 6-distinct suicide."""
    move = choose_move(
        cards, tray, minimum=2.0, scores=rankings, hints=hints, allow_unlock=False,
        paths=paths, blind_piles=blind_piles, memory_stats=memory_stats, belief=belief,
    )
    if move:
        return move

    tray_counts = {k: v for k, v in tray.items() if v > 0}
    cont_ranks = [
        r for r in rankings
        if _has_next_legal_continuation(cards, tray_counts, hints, r["index"])
    ]
    non_fatal_ranks = cont_ranks or [r for r in rankings if _after_tray_stats(tray_counts, r["card"]["kind"])[1] < 6]
    safe_ranks = non_fatal_ranks if non_fatal_ranks else list(rankings)
    safe_indices = {r["index"] for r in safe_ranks}

    if paths:
        unlock_rows = [row for row in safe_ranks if "unlock" in row]
        if unlock_rows:
            def unlock_rank(row):
                plan = row["unlock"]
                safe_chain = plan.get("chain_peak", plan["peak"]) <= 5
                return (
                    0 if plan["peak"] <= 5 else 1,
                    0 if len(plan.get("path", ())) <= 2 else 1,
                    0 if safe_chain else 1,
                    -plan["triples_cleared"] if safe_chain else 0,
                    plan["quality"],
                    0 if row.get("dark_reveals") else 1,
                    -row["score"],
                    -row.get("ml_win_prob", 0.0),
                    -row.get("excavation", 0.0),
                )
            best = min(unlock_rows, key=unlock_rank)
            plan = best["unlock"]
            strategy = "chained_unlock" if plan["is_chained"] else "observed_unlock"
            out = {
                "card": best["card"],
                "strategy": strategy,
                "modeled_score": best["score"],
                "unlock": plan,
            }
            if "ml_win_prob" in best:
                out["ml_win_prob"] = best["ml_win_prob"]
            return out

    if safe_ranks:
        best = safe_ranks[0]
        if best["score"] >= 0.55:
            out = {"card": best["card"], "strategy": "recovery_simulation", "modeled_score": best["score"]}
            if "ml_win_prob" in best:
                out["ml_win_prob"] = best["ml_win_prob"]
            return out

        # Check Neural-Guided Determinized Belief-State Search when model is available or tray is tight.
        if belief is None:
            model = get_model()
            if model is not None:
                belief = belief_search(
                    cards, tray, hints=hints, blind_piles=blind_piles,
                    memory_stats=memory_stats, chains=paths, model=model,
                    worlds=8, shortlist_k=8, horizon=14,
                )
        if belief and belief.get("candidates"):
            c_stats = belief["candidates"]
            eligible_b = [idx for idx in c_stats.keys() if not safe_indices or idx in safe_indices] or list(c_stats.keys())
            best_b_idx = max(
                eligible_b,
                key=lambda idx: (
                    c_stats[idx]["search_score"],
                    c_stats[idx]["ml_win_prob"],
                    c_stats[idx]["policy_prob"],
                ),
            )
            b_row = c_stats[best_b_idx]
            if b_row["search_score"] >= 0.48 or (belief.get("model_loaded") and b_row["ml_win_prob"] >= 0.45):
                strat = "belief_mcts" if not belief.get("model_loaded") else "ml_policy"
                return {
                    "card": cards[best_b_idx],
                    "strategy": strat,
                    "modeled_score": b_row["search_score"],
                    "ml_win_prob": b_row["ml_win_prob"],
                }

        # Strategic deep-stack dig when survival is moderately strong and excavation payoff is high.
        dig_candidates = [
            row for row in safe_ranks
            if row["score"] >= 0.42 and row["after_slots"] <= 4
            and (row.get("dark_reveals") or row["card"].get("stack_depth", 0.0) >= 2.0
                 or row["card"].get("blind_pile_len", 0) >= 2)
        ]
        if dig_candidates:
            pick = max(
                dig_candidates,
                key=lambda row: (
                    row["score"]
                    + 0.08 * len(row.get("dark_reveals", ()))
                    + 0.03 * min(5.0, row["card"].get("stack_depth", 0.0))
                    + 0.02 * min(6, row["card"].get("blind_pile_len", 0))
                    + 0.15 * row.get("ml_win_prob", 0.0),
                    -row["after_slots"],
                ),
            )
            out = {"card": pick["card"], "strategy": "strategic_dig", "modeled_score": pick["score"]}
            if "ml_win_prob" in pick:
                out["ml_win_prob"] = pick["ml_win_prob"]
            return out

        if scouts > 0 and tray.total() <= 3:
            probes = [row for row in safe_ranks if row["score"] >= 0.25 and row["after_slots"] <= 4]
            if probes:
                pick = max(
                    probes,
                    key=lambda row: (
                        row["score"]
                        + min(0.14, sum(0.06 for hint in row.get("dark_reveals", ()) if len(hint["blockers"]) == 1))
                        + min(0.08, 0.02 * row["card"].get("stack_depth", 0.0))
                        + 0.12 * row.get("ml_win_prob", 0.0),
                        -row["after_slots"],
                    ),
                )
                return {"card": pick["card"], "strategy": "scout", "modeled_score": pick["score"]}

        if scouts > 0 and tray.total() == 4:
            targeted = [
                row for row in safe_ranks
                if row["score"] >= 0.30 and row["after_slots"] <= 5
                and any(len(h["blockers"]) == 1 and h.get("confidence", 0.0) >= 0.85
                        for h in row.get("dark_reveals", ()))
            ]
            if targeted:
                pick = max(targeted, key=lambda row: (row["score"], len(row.get("dark_reveals", ()))))
                return {"card": pick["card"], "strategy": "scout", "modeled_score": pick["score"]}

        # Eliminate premature mid-game quits: pick strongest non-fatal ML / belief / pair-matching move!
        if belief and belief.get("candidates"):
            c_stats = belief["candidates"]
            eligible_b = [idx for idx in c_stats.keys() if not safe_indices or idx in safe_indices] or list(c_stats.keys())
            best_b_idx = max(eligible_b, key=lambda idx: (c_stats[idx]["search_score"], c_stats[idx]["ml_win_prob"]))
            b_row = c_stats[best_b_idx]
            return {
                "card": cards[best_b_idx],
                "strategy": "ml_policy" if belief.get("model_loaded") else "belief_mcts",
                "modeled_score": b_row["search_score"],
                "ml_win_prob": b_row["ml_win_prob"],
            }
        fallback = max(
            safe_ranks,
            key=lambda row: (
                1 if _after_tray_stats(tray_counts, row["card"]["kind"])[2] > 0 else 0,
                row.get("ml_win_prob", 0.0) * 0.6 + row["score"] * 0.4,
                tray[row["card"]["kind"]],
                row.get("excavation", 0.0),
                -row["after_slots"],
            ),
        )
        strat = "ml_policy" if "ml_win_prob" in fallback else "strategic_dig"
        out = {"card": fallback["card"], "strategy": strat, "modeled_score": fallback["score"]}
        if "ml_win_prob" in fallback:
            out["ml_win_prob"] = fallback["ml_win_prob"]
        return out
    return None
