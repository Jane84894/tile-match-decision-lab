"""Budgeted state-aggregated information-set & CVaR search over sampled tile layouts."""
from collections import Counter, defaultdict
from math import log, sqrt
from random import Random
from time import monotonic

import posterior
import solver


class World:
    def __init__(self, nodes):
        self.nodes = nodes
        self.kinds = [node[0] for node in nodes]
        exposed, children = solver._build_world_graph(nodes)
        self.initial = tuple(exposed)
        self.children = children
        self.all_removed = (1 << len(nodes)) - 1
        self.complete = not getattr(nodes, "unplaced", 0)
        self.heights = [float(node[2]) + 0.45 * int(node[4]) for node in nodes]

    def advance(self, removed, available, action):
        removed |= 1 << action
        available = [node for node in available if node != action]
        available.extend(child for child in self.children[action]
                         if (self.nodes[child][3] & ~removed) == 0)
        available.sort()
        return removed, tuple(available)

    def observation(self, available):
        return tuple((node, self.kinds[node]) for node in available)


def _after(tray, kind):
    result = dict(tray)
    count = result.get(kind, 0)
    if count == 2:
        del result[kind]
    else:
        result[kind] = count + 1
    return result


def _legal(tray, observation):
    total = sum(tray.values())
    return [(node, kind) for node, kind in observation
            if tray.get(kind, 0) == 2 or (total < 6 and len(tray) + int(kind not in tray) < 6)]


class BudgetExceeded(Exception):
    pass


def exact_observation_scores(samples, tray, candidates, *, deadline=float("inf"), max_states=18000):
    worlds = [World(sample) for sample in samples]
    if not worlds:
        return {}
    root = worlds[0].observation(worlds[0].initial)
    if any(world.observation(world.initial) != root for world in worlds):
        raise ValueError("样本的初始可见牌不一致")
    memo = {}

    def evaluate(removed, group, counts, observation):
        key = (removed, group, tuple(sorted(counts.items())))
        if key in memo:
            return memo[key]
        if len(memo) >= max_states or monotonic() >= deadline:
            raise BudgetExceeded
        if not observation:
            return sum(worlds[index].complete and removed == worlds[index].all_removed and not counts
                       for index in group) / len(group)
        available = tuple(node for node, _ in observation)
        result = max((take(removed, group, counts, available, node, kind)
                      for node, kind in _legal(counts, observation)), default=0.0)
        memo[key] = result
        return result

    def take(removed, group, counts, available, node, kind):
        after = _after(counts, kind)
        if sum(after.values()) >= 7:
            return 0.0
        branches = defaultdict(list)
        for index in group:
            world = worlds[index]
            child, next_available = world.advance(removed, available, node)
            branches[world.observation(next_available)].append(index)
        return sum(len(ids) * evaluate(child, tuple(ids), after, observation)
                   for observation, ids in branches.items()) / len(group)

    group = tuple(range(len(worlds)))
    available = tuple(node for node, _ in root)
    wanted = set(candidates)
    return {node: take(0, group, tray, available, node, kind)
            for node, kind in _legal(tray, root) if node in wanted}


def search_limits(slots, candidates, recovery=False, deep=False):
    if deep:
        if slots >= 3 or recovery:
            return (20, 42 if candidates >= 5 else 48)
        return (16, 32)
    if slots >= 4 or recovery:
        return (14, 30 if candidates >= 4 else 36)
    return (12, 22)


def deliberation_profile(slots, candidates, distinct_tray=0, recovery=False, deep=False, opening=False):
    """Return adaptive deliberation config: (tier, world_count, limits, budget_s, stage1_iters, stage2_iters)."""
    if not deep:
        if opening:
            return ("opening_fast", 32, (4, 7), 1.2, max(144, candidates * 16), max(480, candidates * 32))
        if slots >= 4 or recovery:
            return ("recovery_fast", 24, search_limits(slots, candidates, recovery=True, deep=False),
                    1.8, max(160, candidates * 16), max(560, candidates * 36))
        return ("standard_fast", 16, search_limits(slots, candidates, recovery=False, deep=False),
                0.95, max(144, candidates * 16), max(480, candidates * 32))

    # Adaptive Deep Deliberation (no per-move timer; time-driven budgets with high iteration caps):
    # - Tier 2 (standard): 5.0s, 128 worlds, 16->32 steps
    # - Tier 3 (watershed): 12.0-18.0s, 176-224 worlds, 20->42/48 steps
    if slots >= 4 or distinct_tray >= 4 or (recovery and slots >= 3):
        return (
            "watershed_heavy",
            224,
            search_limits(slots, candidates, recovery=True, deep=True),
            16.0,
            max(4000, candidates * 400),
            60000,
        )
    if slots >= 3 or distinct_tray >= 3 or recovery:
        return (
            "watershed",
            176,
            search_limits(slots, candidates, recovery=True, deep=True),
            11.0,
            max(3000, candidates * 300),
            45000,
        )
    return (
        "standard_deep",
        128,
        search_limits(slots, candidates, recovery=False, deep=True),
        5.0,
        max(2000, candidates * 220),
        30000,
    )


def _public_scores(counts, actions, observed, heights=None):
    frequencies = Counter(kind for _, kind in observed)
    total = sum(counts.values())
    space = 6 - total
    distinct = len(counts)
    max_h = max((heights[idx] for idx, _ in observed), default=0.0) if heights else 0.0
    out = {}
    for index, kind in actions:
        tc = counts.get(kind, 0)
        freq = frequencies[kind]
        completes = 3.4 * (tc == 2)
        can_triple = 1.35 * (tc + freq >= 3 and total - tc <= 4)
        pair_syn = 0.42 * tc
        new_singleton_pen = 0.0
        if tc == 0:
            if distinct >= 4:
                new_singleton_pen = 1.15
            elif space <= 2:
                new_singleton_pen = 0.65
            elif distinct >= 3 and freq < 2:
                new_singleton_pen = 0.32
        h_bonus = 0.0
        if heights and max_h >= 1.5 and total <= 3:
            h = heights[index]
            if h >= max_h - 0.85:
                h_bonus += 0.28
            elif h < 0.25 and tc == 0:
                h_bonus -= 0.24
        out[index] = completes + can_triple + pair_syn - new_singleton_pen + h_bonus
    return out


def _public_info_key(removed, counts, observed):
    """Purely observable state-aggregation key to prevent MCTS tree splintering on hidden flips."""
    tray_key = tuple(sorted(counts.items()))
    vis_counts = Counter(kind for _, kind in observed)
    ready_pairs = tuple(sorted(k for k, c in counts.items() if c == 2 and vis_counts[k] > 0))
    ready_triples = tuple(sorted(k for k, vc in vis_counts.items() if vc + counts.get(k, 0) >= 3))
    pair_syns = sum(1 for k, c in counts.items() if c == 1 and vis_counts[k] > 0)
    return (removed, tray_key, ready_pairs, ready_triples, min(3, pair_syns))


def _leaf(tray, observed, cleared, steps, height_shaved=0.0):
    total = sum(tray.values())
    distinct = len(tray)
    if total >= 7 or distinct >= 6:
        return 0.0
    pairs = sum(count == 2 for count in tray.values())
    singletons = distinct - pairs
    matches = Counter(kind for _, kind in observed)
    ready_pairs = sum(matches[kind] > 0 and count == 2 for kind, count in tray.items())
    ready_triples = sum(1 for kind, cnt in matches.items()
                        if cnt + tray.get(kind, 0) >= 3 and total - tray.get(kind, 0) <= 4)
    # 5 distinct singletons with no ready completion is virtually dead.
    if distinct == 5 and pairs == 0 and ready_triples == 0:
        return 0.25
    singleton_pen = max(0, singletons - 2) * 0.08 + max(0, singletons - 3) * 0.11
    clear_rate = min(1.0, cleared / max(1.0, steps / 3.2))
    shave_bonus = min(0.08, 0.012 * height_shaved)
    val = (
        0.52
        + 0.042 * (6 - total)
        + 0.055 * min(2, ready_pairs)
        + 0.04 * min(2, ready_triples)
        + 0.025 * pairs
        + 0.18 * clear_rate
        + shave_bonus
        - singleton_pen
    )
    return max(0.28, min(0.96, val))


def _death_progress_reward(steps_taken, horizon, cleared, height_shaved=0.0):
    """Smooth bounded survival-progress return for mid-horizon deaths so MCTS & CVaR never vanish to 0."""
    if steps_taken <= 2 or horizon < 12:
        return 0.0
    step_frac = min(1.0, (steps_taken - 1) / max(1.0, float(horizon)))
    clear_frac = min(1.0, cleared / max(1.0, horizon / 4.5))
    shave_frac = min(1.0, height_shaved / 10.0)
    return round(min(0.46, 0.28 * (step_frac ** 1.15) + 0.14 * clear_frac + 0.04 * shave_frac), 4)


def _playout_pick(counts, actions, observed, heights, rng):
    """Fast tactical playout policy (strictly observable — zero peeking at hidden nodes)."""
    frequencies = Counter(kind for _, kind in observed)
    total = sum(counts.values())
    distinct = len(counts)
    max_h = max((heights[idx] for idx, _ in observed), default=0.0)
    best_action = actions[0]
    best_key = None
    for index, kind in actions:
        tc = counts.get(kind, 0)
        freq = frequencies[kind]
        completes = 1 if tc == 2 else 0
        after_dist = distinct - 1 if tc == 2 else (distinct if tc == 1 else distinct + 1)
        after_pairs = sum(1 for v in counts.values() if v == 2) - (1 if tc == 2 else 0) + (1 if tc == 1 else 0)
        not_danger5 = 0 if (after_dist == 5 and after_pairs == 0) else 1
        can_triple = 1 if (tc + freq >= 3 and total - tc <= 4) else 0
        pair_match = 1 if (tc == 1 or (freq >= 2 and total <= 4)) else 0
        h = heights[index]
        level_top = 0.25 if (max_h >= 1.5 and total <= 3 and h >= max_h - 0.85) else 0.0
        buf_pen = -0.22 if (max_h >= 1.5 and total <= 3 and h < 0.25 and tc == 0) else 0.0
        dig = (min(5.0, h) * 0.14 if total <= 4 else min(3.0, h) * 0.04) + level_top + buf_pen
        key = (
            completes,
            not_danger5,
            can_triple,
            pair_match,
            tc + dig + rng.random() * 0.05,
        )
        if best_key is None or key > best_key:
            best_key = key
            best_action = (index, kind)
    return best_action


def _search_stage(worlds, tray, root, priors, horizon, iterations, deadline, rng, opening=False,
                  allowed_root=None):
    tree = {}
    visits = 0
    achieved = 0
    root_actions = [a for a in root if allowed_root is None or a[0] in allowed_root]
    if not root_actions:
        return {}, 0, 0, 0, {}, {}
    root_prior = {node: priors.get(node, 0.0) for node, _ in root_actions}
    samples = list(range(len(worlds)))
    rng.shuffle(samples)
    root_order = [node for node, _ in sorted(root_actions, key=lambda a: -root_prior[a[0]])]
    # Per-(root_action, world_idx) accumulators for true CVaR-25% calculation across distinct worlds.
    world_stats = {node: defaultdict(lambda: [0, 0.0]) for node, _ in root_actions}
    step_totals = {node: 0 for node, _ in root_actions}

    for it in range(iterations):
        if it > 0 and monotonic() >= deadline:
            break
        world_idx = samples[0]
        world = worlds[world_idx]
        removed, available, counts = 0, world.initial, dict(tray)
        state_key = ()
        path = []
        cleared = 0
        first_clear = 0
        height_shaved = 0.0
        finished = False
        lost = False
        reward = 0.0
        chosen_root = None
        in_tree = True
        steps_taken = 0
        for step in range(horizon):
            observed = world.observation(available)
            if not observed:
                finished = world.complete and removed == world.all_removed and not counts
                lost = world.complete and not finished
                reward = float(finished) if world.complete else _leaf(
                    counts, (), cleared, max(1, step), height_shaved=height_shaved
                )
                break
            actions = root_actions if step == 0 else _legal(counts, observed)
            if not actions:
                lost = True
                if not opening:
                    reward = _death_progress_reward(steps_taken, horizon, cleared, height_shaved)
                break
            if in_tree:
                existed = state_key in tree
                parent = tree.setdefault(state_key, {})
                if step == 0:
                    public = root_prior
                    order = sorted(actions, key=lambda a: (-public.get(a[0], 0), a[0]))
                    if it < 2 * len(root_order):
                        selected = root_order[it % len(root_order)]
                        order = [action for action in actions if action[0] == selected]
                else:
                    public = _public_scores(counts, actions, observed, world.heights)
                    order = sorted(actions, key=lambda a: (-public.get(a[0], 0), a[0]))
                    parent_visits = sum(record[0] for record in parent.values())
                    order = order[:max(3, 2 + int(sqrt(parent_visits)))]
                total_visits = sum(record[0] for record in parent.values())

                def priority(action):
                    index, _ = action
                    record = parent.get(index)
                    if record is None or record[0] == 0:
                        return 2.5 + public.get(index, 0.0) * 0.05
                    n, value, _, _, _ = record
                    return value / n + 0.72 * sqrt(log(total_visits + 1) / n) + 0.18 * public.get(index, 0.0) / (n + 2)

                node, kind = max(order, key=priority)
                record = parent.setdefault(node, [0, 0.0, 0, 0, 0])
                if step == 0:
                    # Each root action cycles through the same shuffled layouts before repeating.
                    world_idx = samples[record[0] % len(samples)]
                    world = worlds[world_idx]
                    available = world.initial
                    chosen_root = node
                path.append(record)
                # Standard MCTS expansion boundary: once we step through a freshly created internal node,
                # switch to the fast tactical playout policy instead of random unvisited exploration!
                if step > 0 and not existed:
                    in_tree = False
            else:
                node, kind = _playout_pick(counts, actions, observed, world.heights, rng)

            steps_taken = step + 1
            cleared += counts.get(kind, 0) == 2
            height_shaved += world.heights[node]
            counts = _after(counts, kind)
            removed, available = world.advance(removed, available, node)
            next_obs = world.observation(available)
            if in_tree:
                state_key = _public_info_key(removed, counts, next_obs)
            if opening and cleared:
                finished = True
                first_clear = step + 1
                spare = 6 - sum(counts.values())
                reward = 0.75 + 0.17 * (1 - first_clear / (horizon + 1)) + 0.08 * spare / 6
                break
            if removed == world.all_removed:
                finished = world.complete and not counts
                lost = world.complete and not finished
                reward = float(finished) if world.complete or opening else _leaf(
                    counts, (), cleared, step + 1, height_shaved=height_shaved
                )
                break
        else:
            next_observed = world.observation(available)
            lost = not _legal(counts, next_observed)
            if lost:
                reward = 0.0 if opening else _death_progress_reward(steps_taken, horizon, cleared, height_shaved)
            else:
                reward = _leaf(counts, next_observed, cleared, horizon, height_shaved=height_shaved)
            if opening:
                reward *= 0.12
        for record in path:
            record[0] += 1
            record[1] += reward
            record[2] += finished
            record[3] += lost
            record[4] += first_clear
        if chosen_root is not None:
            ws = world_stats[chosen_root][world_idx]
            ws[0] += 1
            ws[1] += reward
            step_totals[chosen_root] += steps_taken
        achieved = max(achieved, steps_taken)
        visits += 1
    return tree.get((), {}), visits, achieved, len(tree), world_stats, step_totals


def _next_step_support(worlds, tray, root):
    support = {}
    for node, kind in root:
        after = _after(tray, kind)
        if sum(after.values()) < 6:
            continue
        good = 0
        for world in worlds:
            removed, available = world.advance(0, world.initial, node)
            good += bool(_legal(after, world.observation(available))) or (
                world.complete and removed == world.all_removed and not after
            )
        support[node] = good / len(worlds)
    return support


def sample_worlds(cards, tray, hints, blind_piles, count, *, seed=18, particles=(), weights=None):
    dag = solver.build_dag(cards, hints)
    rng = Random(seed)
    samples = []
    # Retain some fresh worlds even when the observed flip matched, since unseen piles are underspecified.
    fraction = min(0.7, len(particles) / (len(particles) + 6))
    if weights:
        weights = [max(1e-12, float(weight)) for weight in weights]
    for _ in range(count):
        world = solver._sample_determinized_world(cards, tray, hints, blind_piles, dag, rng)
        if particles and rng.random() < fraction:
            queues = rng.choices(particles, weights=weights)[0]
            posterior.condition_world(world, cards, len(hints), queues)
        samples.append(world)
    return samples


def _has_immediate_self_unlock(index, cards, dag, paths=None):
    """True when clicking `index` immediately unblocks an ironclad L1 hint of the same kind (or a confirmed clear)."""
    if paths and index in paths and paths[index].get("peak", 7) <= 6:
        return True
    if not dag or index >= len(cards):
        return False
    kind = cards[index]["kind"]
    bit = 1 << index
    n_cards = dag["n_cards"]
    n_total = dag["n_total"]
    kinds = dag["kinds"]
    parent_masks = dag["parent_masks"]
    confs = dag["confidences"]
    for d in range(n_cards, n_total):
        if kinds[d] == kind and parent_masks[d] == bit and confs[d] >= 0.78:
            return True
    return False


def _strategic_adjust(cards, tray, dag, index, paths=None):
    """Subtle tie-breaking for level-top shaving, buffer protection, ironclad unlocks & tray discipline."""
    card = cards[index]
    tc = tray.get(card["kind"], 0)
    distinct = sum(1 for v in tray.values() if v > 0)
    pairs = sum(1 for v in tray.values() if v == 2)
    adj = 0.0

    # Reward confirmed low-peak ironclad unlock chains that clear a triple without stranding slots.
    if paths and index in paths:
        plan = paths[index]
        if plan.get("peak", 7) <= 5:
            adj += 0.032 + 0.012 * min(2, int(plan.get("triples_cleared", 1)) - 1)

    # Tray Singleton Discipline:
    # - At distinct == 4 (no pairs), opening a 5th singleton is near-fatal: strongly favor forming a pair.
    # - At distinct == 3 (no pairs), NEVER blindly burn a slot on a zero-reveal surface card just to form a dead pair
    #   when no 3rd copy is visible — leave that card on the board as a free saved match and dig stacks/blind piles!
    desc = dag["descendant_counts"][index] if dag else 0
    blind = int(card.get("blind_pile_len", 0))
    sd = float(card.get("stack_depth", 0.0))
    digs_new = blind >= 1 or desc >= 1 or sd >= 1.2
    vis_same = sum(1 for c in cards if c["kind"] == card["kind"])
    self_unlock = _has_immediate_self_unlock(index, cards, dag, paths=paths)
    if distinct >= 4 and pairs == 0:
        if tc == 1:
            adj += 0.025 if digs_new else 0.012
        elif tc == 0:
            # Exempt cards that immediately reveal an ironclad same-kind L1 tile (1-step self-pair, not a dead 5th singleton!)
            if self_unlock:
                adj += 0.010
            else:
                adj -= 0.08
    elif distinct == 3 and pairs == 0:
        if tc == 1:
            if digs_new or vis_same >= 2:
                adj += 0.012
            else:
                # Zero-reveal surface card with no 3rd copy visible: keep as free board buffer!
                adj -= 0.015
        elif tc == 0:
            adj -= 0.006

    if len(cards) < 6 or tray.total() > 3:
        # Even in tight late-game trays (4-5 slots), gently prefer cards that actually uncover new cards
        # over guaranteed zero-reveal surface cards as a tie-breaker.
        if tray.total() >= 4 and tc < 2:
            if blind >= 1 or desc >= 1:
                adj += 0.005
            elif sd < 0.75 and blind == 0 and desc == 0:
                adj -= 0.005
        return adj
    eff_heights = [
        float(c.get("stack_depth", 0.0)) + 0.45 * int(c.get("blind_pile_len", 0))
        for c in cards
    ]
    max_h = max(eff_heights, default=0.0)
    if max_h < 1.5:
        return adj
    h = eff_heights[index]
    # Pure flat surface buffer card: preserve for mid/late-game rescue unless completing an urgent pair.
    is_flat_buffer = sd < 0.25 and blind == 0 and desc == 0
    if is_flat_buffer and tc < 2:
        return adj - 0.032
    # Keep level-top & blind-pile bonuses subtle so they act as disciplined co-balancing nudges
    # without overriding a real CVaR lead or confirmed zero-net-slot unlock chain.
    if h >= max_h - 0.85:
        adj += 0.010
    total_blind = sum(int(c.get("blind_pile_len", 0)) for c in cards)
    if blind >= 2:
        adj += min(0.010, 0.0014 * blind)
        # Proactive mid-game blind-pile co-balancing when tray is empty/low (<=1) and blind piles are still tall (>=6).
        if tray.total() <= 1 and blind >= 6 and total_blind >= 10:
            adj += 0.016 if (vis_same >= 2 or tc >= 1) else 0.008
    return adj


def _candidate_rows(records, first_clear, world_stats=None, step_totals=None,
                    cards=None, tray=None, dag=None, paths=None):
    rows = {}
    for index, (n, value, clear, dead, steps) in records.items():
        if n <= 0:
            continue
        mean_score = value / n
        dead_rate = dead / n
        cvar25 = mean_score
        if world_stats and index in world_stats and world_stats[index]:
            per_world = sorted(val / cnt for cnt, val in world_stats[index].values() if cnt > 0)
            if per_world:
                tail = max(1, len(per_world) // 4)
                cvar25 = sum(per_world[:tail]) / tail
        avg_steps = (step_totals.get(index, 0) / n) if step_totals else 0.0
        strat_adj = _strategic_adjust(cards, tray, dag, index, paths=paths) if (cards is not None and tray is not None and not first_clear) else 0.0
        composite = 0.62 * mean_score + 0.38 * cvar25 - 0.04 * dead_rate + strat_adj
        row = {
            "score": round(mean_score, 4),
            "cvar25": round(cvar25, 4),
            "composite": round(composite, 4),
            "cleared": round(clear / n, 4),
            "dead": round(dead_rate, 4),
            "avg_steps": round(avg_steps, 2),
            "visits": n,
            "strategic_adj": round(strat_adj, 4),
        }
        if first_clear:
            row["first_clear_steps"] = (steps / clear) if clear else None
        rows[index] = row
    return rows


def search(cards, tray, hints=(), blind_piles=(), rankings=(), paths=None, *, recovery=False, seed=18,
           opening=False, samples=None, deep=False, fight_to_end=False, prop_alert_threshold=0.08):
    if not cards:
        return {"move": None, "candidates": {}, "stages": []}
    root = _legal(tray, tuple((index, card["kind"]) for index, card in enumerate(cards)))
    if not root:
        return {"move": None, "candidates": {}, "stages": []}
    started = monotonic()
    rng = Random(seed)
    dag = solver.build_dag(cards, hints)
    distinct_tray = sum(1 for v in tray.values() if v > 0)
    tier, default_worlds, limits, budget, stage1_iters, stage2_iters = deliberation_profile(
        tray.total(), len(root), distinct_tray=distinct_tray, recovery=recovery, deep=deep, opening=opening
    )
    if samples is None:
        samples = sample_worlds(cards, tray, hints, blind_piles, default_worlds, seed=seed)
    sample_count = len(samples)
    worlds = [World(sample) for sample in samples]
    incomplete = sum(not world.complete for world in worlds)
    next_support = _next_step_support(worlds, tray, root)
    prior = _public_scores(tray, root, tuple(root), [float(c.get("stack_depth", 0.0)) + 0.45 * int(c.get("blind_pile_len", 0)) for c in cards])
    old_rank = {row["index"]: float(row["score"]) for row in rankings}
    paths = paths or {}
    for index in prior:
        prior[index] += old_rank.get(index, 0.45) + 0.45 * (index in paths)
        prior[index] += 0.04 * min(6, dag["descendant_counts"][index])

    stages = []
    exact_limit_nodes = 20 if deep else 15
    if not opening and not incomplete and max(map(len, samples)) <= exact_limit_nodes:
        try:
            scores = exact_observation_scores(
                samples, tray, (i for i, _ in root),
                deadline=monotonic() + (1.2 if deep else 0.25),
            )
            candidates = {
                i: {
                    "score": round(score, 4), "cvar25": round(score, 4),
                    "composite": round(score, 4), "cleared": round(score, 4),
                    "dead": round(1 - score, 4), "avg_steps": float(max(map(len, samples))),
                    "visits": sample_count, "strategic_adj": 0.0,
                }
                for i, score in scores.items()
            }
            stages.append({"depth": max(map(len, samples)), "reached": max(map(len, samples)),
                           "simulations": sample_count, "method": "observation_exact"})
            return _finish_with_recovery(
                cards, tray, prior, candidates, stages, worlds, started,
                next_support, root, rng, dag=dag, tier=tier,
                fight_to_end=fight_to_end, prop_alert_threshold=prop_alert_threshold,
            )
        except BudgetExceeded:
            pass

    candidates = {}
    allowed_root = None
    for i, limit in enumerate(limits):
        until = started + budget * (0.34 if i == 0 else 1.0)
        iters = stage2_iters if i else stage1_iters
        # Sequential Halving in deep stage 2: focus compute on top candidates while preserving all stage-1 scores.
        if i > 0 and deep and len(candidates) > 6 and not opening:
            ranked_stage1 = sorted(
                candidates.keys(),
                key=lambda idx: (candidates[idx]["composite"], candidates[idx]["cvar25"], candidates[idx]["score"]),
                reverse=True,
            )
            keep_k = min(len(ranked_stage1), 6 if tray.total() >= 3 else 8)
            allowed_root = set(ranked_stage1[:keep_k])
        records, count, reached, nodes, w_stats, s_totals = _search_stage(
            worlds, tray, root, prior, limit, iters,
            max(until, monotonic() + 0.08), rng, opening=opening, allowed_root=allowed_root,
        )
        rows = _candidate_rows(records, opening, w_stats, s_totals, cards=cards, tray=tray, dag=dag, paths=paths)
        if opening:
            candidates = rows
        else:
            candidates.update(rows)
        stages.append({
            "depth": limit,
            "reached": reached,
            "simulations": count,
            "tree_nodes": nodes,
            "method": "cvar_infoset_mcts" if deep else "observation_mcts",
            "focused_candidates": len(allowed_root) if allowed_root is not None else len(root),
        })
        if i == 0 and not recovery and tray.total() < 3 and not deep:
            ordered = sorted(rows.values(), key=lambda row: row["score"], reverse=True)
            if ordered and ordered[0]["cleared"] >= 0.9 and (
                len(ordered) == 1 or ordered[0]["score"] - ordered[1]["score"] > 0.18
            ):
                break
    if opening:
        return _finish(
            cards, tray, prior, candidates, stages, sample_count, started, next_support,
            objective="first_clear", incomplete=incomplete, tier=tier,
            fight_to_end=False, prop_alert_threshold=prop_alert_threshold, dag=dag,
        )
    return _finish_with_recovery(
        cards, tray, prior, candidates, stages, worlds, started,
        next_support, root, rng, dag=dag, tier=tier,
        fight_to_end=fight_to_end, prop_alert_threshold=prop_alert_threshold,
    )


def _finish_with_recovery(cards, tray, prior, candidates, stages, worlds, started, next_support, root, rng,
                          *, dag=None, tier="standard", fight_to_end=False, prop_alert_threshold=0.08):
    incomplete = sum(not world.complete for world in worlds)
    result = _finish(
        cards, tray, prior, candidates, stages, len(worlds), started, next_support,
        incomplete=incomplete, tier=tier, fight_to_end=fight_to_end,
        prop_alert_threshold=prop_alert_threshold, dag=dag,
    )
    if result["move"]:
        return result
    # Fallback next_clear search when full-clear returned zero (e.g., incomplete small board or extreme endgame).
    horizon = 7
    records, count, reached, nodes, w_stats, s_totals = _search_stage(
        worlds, tray, root, prior, horizon, max(400, len(root) * 24),
        monotonic() + 0.45, rng, opening=True,
    )
    next_stage = {"depth": horizon, "reached": reached, "simulations": count,
                  "tree_nodes": nodes, "method": "next_clear_mcts"}
    next_result = _finish(
        cards, tray, prior,
        _candidate_rows(records, True, w_stats, s_totals, cards=cards, tray=tray, dag=dag),
        [*stages, next_stage], len(worlds), started, next_support,
        objective="next_clear", incomplete=incomplete, tier=tier,
        fight_to_end=fight_to_end, prop_alert_threshold=prop_alert_threshold, dag=dag,
    )
    if next_result["move"]:
        return next_result
    result["stages"].append(next_stage)
    result["elapsed_ms"] = next_result["elapsed_ms"]
    return result


def _finish(cards, tray, prior, candidates, stages, sample_count, started, next_support,
            *, objective="clear_board", incomplete=0, tier="standard",
            fight_to_end=False, prop_alert_threshold=0.08, dag=None):
    opening = objective != "clear_board"
    for index, rate in next_support.items():
        if index in candidates:
            candidates[index]["next_legal"] = round(rate, 4)
    if opening:
        kind_counts = Counter(card["kind"] for card in cards)
        for index, row in candidates.items():
            kind = cards[index]["kind"]
            needed = 3 - tray[kind]
            if kind_counts[kind] >= needed and tray.total() + needed - 1 <= 6:
                row["known_clear_steps"] = needed
    tray_counts = {k: v for k, v in tray.items() if v > 0}

    def _not_danger5(index):
        _, after_dist, after_pairs, _ = solver._after_tray_stats(tray_counts, cards[index]["kind"])
        if after_dist == 5 and after_pairs == 0:
            return _has_immediate_self_unlock(index, cards, dag)
        return True

    positive = [
        index for index, row in candidates.items()
        if (row.get("known_clear_steps") or (
            row["score"] > 0 and (not opening or row["cleared"] > 0)
            and next_support.get(index, 1.0) >= 0.55
        ))
    ]
    # Ironclad 5-Singleton Guard: never enter 5 distinct singletons (0 pairs) when a non-danger5 alternative exists
    # (e.g., forming a pair with a card already in the tray), unless the danger5 move has overwhelming CVaR >= 0.25.
    if not opening and positive:
        safe_pos = [idx for idx in positive if _not_danger5(idx)]
        if safe_pos:
            positive = [
                idx for idx in positive
                if _not_danger5(idx) or candidates[idx].get("cvar25", 0.0) >= 0.25
            ]

    def preference(index):
        row = candidates[index]
        slots = solver.add_card(tray, cards[index]["kind"]).total()
        if opening:
            known = row.get("known_clear_steps")
            return (
                known is not None,
                1.0 if known else row["cleared"],
                -(known or row["first_clear_steps"] or 99),
                -slots,
                row["score"],
                prior[index],
            )
        return (
            1 if _not_danger5(index) else 0,
            row.get("composite", row["score"] - 0.12 * row["dead"]),
            row.get("cvar25", row["score"]),
            -row["dead"],
            row.get("avg_steps", 0.0),
            -slots,
            prior[index],
        )

    pick = max(positive, key=preference, default=None)
    desperate = False
    if pick is None and fight_to_end and candidates and not opening:
        # Fight-to-the-end: never quit prematurely at 4/7 or 5/7 when any non-suicidal fighting move exists!
        # Still reject guaranteed-death 6th-slot moves with 0 next_legal support.
        fighters = []
        for index, row in candidates.items():
            after_total, after_dist, _, _ = solver._after_tray_stats(tray_counts, cards[index]["kind"])
            if after_total >= 7 or after_dist >= 6:
                continue
            if after_total == 6 and next_support.get(index, 0.0) <= 0.0:
                continue
            fighters.append(index)
        if fighters:
            pick = max(
                fighters,
                key=lambda idx: (
                    1 if _not_danger5(idx) else 0,
                    next_support.get(idx, 1.0) >= 0.35,
                    candidates[idx].get("composite", candidates[idx]["score"]),
                    candidates[idx].get("avg_steps", 0.0),
                    -candidates[idx]["dead"],
                    dag["descendant_counts"][idx] if dag else 0,
                    prior[idx],
                ),
            )
            desperate = True

    move = None
    best_win = 0.0
    best_cvar = 0.0
    best_avg_steps = 0.0
    if pick is not None:
        row = candidates[pick]
        best_win = float(row["score"])
        best_cvar = float(row.get("cvar25", row["score"]))
        best_avg_steps = float(row.get("avg_steps", 0.0))
        if desperate:
            strategy = "desperate_fight"
        else:
            strategy = {
                "first_clear": "opening_clear",
                "next_clear": "next_clear_search",
                "clear_board": "observation_search",
            }[objective]
        move = {
            "card": cards[pick],
            "strategy": strategy,
            "modeled_score": round(row["score"], 4),
            "cvar25": round(best_cvar, 4),
            "composite_score": round(row.get("composite", row["score"]), 4),
            "sample_dead_rate": round(row["dead"], 4),
            "avg_survival_steps": round(best_avg_steps, 2),
        }
        if opening:
            known = row.get("known_clear_steps")
            move.update(
                first_clear_rate=1.0 if known else round(row["cleared"], 4),
                first_clear_steps=float(known) if known else round(row["first_clear_steps"], 2),
                opening_evidence="visible" if known else "sampled",
            )
    elif candidates:
        top_row = max(candidates.values(), key=lambda r: r.get("composite", r["score"]))
        best_win = float(top_row["score"])
        best_cvar = float(top_row.get("cvar25", top_row["score"]))
        best_avg_steps = float(top_row.get("avg_steps", 0.0))

    prop_alert = {
        "triggered": bool(
            not opening
            and 3 <= tray.total() <= 5
            and candidates
            and (
                best_win < prop_alert_threshold
                or (best_cvar < prop_alert_threshold * 0.5 and best_avg_steps < 5.0)
            )
        ),
        "best_win_prob": round(best_win, 4),
        "best_cvar25": round(best_cvar, 4),
        "best_avg_steps": round(best_avg_steps, 2),
        "threshold": round(float(prop_alert_threshold), 4),
        "recommended_prop": "洗牌或移出3张" if tray.total() >= 4 else "洗牌",
    }
    return {
        "move": move,
        "objective": objective,
        "tier": tier,
        "candidates": candidates,
        "stages": stages,
        "worlds": sample_count,
        "incomplete_worlds": incomplete,
        "best_cvar25": round(best_cvar, 4),
        "prop_alert": prop_alert,
        "elapsed_ms": round((monotonic() - started) * 1000),
    }
