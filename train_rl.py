"""Parallel multi-core self-play RL trainer and A/B Arena evaluator for 3D tile matching."""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import json
import os
from pathlib import Path
from random import Random
import sys
import time

import numpy as np

import game_env
import ml_model
import solver


def _parse_archetypes(value):
    if not value or value == "all":
        return list(game_env.ARCHETYPES)
    items = [item.strip() for item in value.split(",") if item.strip()]
    for item in items:
        if item not in game_env.ARCHETYPES:
            raise ValueError(f"Unknown archetype: {item}")
    return items


def _make_worker_net(weights_dict, hidden_dim, metadata=None):
    if weights_dict is None:
        return None
    net = ml_model.PolicyValueNet(hidden_dim=hidden_dim)
    for k, v in weights_dict.items():
        net.params[k] = v.astype(np.float32)
    if metadata:
        net.metadata = dict(metadata)
    return net


def _play_naive_episode(arch, diff, seed):
    env = game_env.TileMatchEnv(archetype=arch, difficulty=diff, seed=seed)
    obs = env.observe()
    cleared_triples = 0
    while not env.done:
        cards, tray = obs["cards"], obs["tray"]
        counts = Counter(c["kind"] for c in cards)
        legal = env.legal_card_indices(obs)
        if not legal:
            break
        pick = max(legal, key=lambda i: (
            counts[cards[i]["kind"]] + tray[cards[i]["kind"]] >= 3
            and tray.total() - tray[cards[i]["kind"]] <= 4,
            tray[cards[i]["kind"]],
            counts[cards[i]["kind"]],
            -i,
        ))
        obs, _, _, info = env.step(pick, obs)
        if info.get("cleared"):
            cleared_triples += 1
    return env.won, cleared_triples, env.steps


def _play_heuristic_episode(arch, diff, seed):
    """Pre-ML hand-coded baseline: visible triples + L1 single-triple len<=5 unlock + basic rollout."""
    env = game_env.TileMatchEnv(archetype=arch, difficulty=diff, seed=seed)
    obs = env.observe()
    cleared_triples = 0
    while not env.done:
        cards, tray, hints = obs["cards"], obs["tray"], obs["hints"]
        # Old heuristic only saw L1 hints (no L2/L3 multi-layer chains or blind_pile_len).
        l1_hints = [h for h in hints if h.get("layer", 1) == 1]
        paths = solver.unlock_paths(cards, tray, l1_hints, max_depth=5, beam_width=24) if l1_hints else {}
        paths = {k: v for k, v in paths.items() if len(v.get("path", ())) <= 5}
        move = solver.choose_move(
            cards, tray, minimum=0.55, scores=(), hints=l1_hints, allow_unlock=True, paths=paths
        )
        if move is None:
            ranks = solver.simulation_scores(cards, tray, l1_hints, trials=8, horizon=7, use_model=False)
            for r in ranks:
                r["dark_reveals"] = [h for h in l1_hints if r["index"] in h.get("blockers", ())]
                if r["index"] in paths:
                    r["unlock"] = paths[r["index"]]
            # Old heuristic picks highest survival/scout without ML or deep blind-pile features.
            if ranks:
                best = ranks[0]
                if paths and any("unlock" in r for r in ranks):
                    pick_r = min((r for r in ranks if "unlock" in r), key=lambda r: (r["unlock"]["quality"], -r["score"]))
                    move = {"card": pick_r["card"]}
                elif best["score"] >= 0.55:
                    move = {"card": best["card"]}
                else:
                    probes = [r for r in ranks if r["after_slots"] <= 4]
                    move = {"card": (probes[0] if probes else best)["card"]}
        if move is None:
            legal = env.legal_card_indices(obs)
            if not legal:
                break
            idx = legal[0]
        else:
            c = move["card"]
            idx = next(i for i, x in enumerate(cards) if x["_node_id"] == c["_node_id"])
        obs, _, _, info = env.step(idx, obs)
        if info.get("cleared"):
            cleared_triples += 1
    return env.won, cleared_triples, env.steps


def _solve_env_exact_endgame(env, obs, max_states=500):
    """Exact backtracking oracle on true remaining subgame when <= 33 tiles remain."""
    remaining_ids = [i for i in range(len(env.nodes)) if i not in env.removed]
    if len(remaining_ids) > 33 or not remaining_ids:
        return None
    nid_to_w = {nid: wi for wi, nid in enumerate(remaining_ids)}
    world_nodes = []
    for wi, nid in enumerate(remaining_ids):
        pm = 0
        for p in env.parents[nid]:
            if p in nid_to_w:
                pm |= 1 << nid_to_w[p]
        node = env.nodes[nid]
        world_nodes.append([
            env.kinds[nid], 0.2, 0.5, pm,
            int(node.get("blind_rank", 0)) if node.get("blind_group", -1) >= 0 else 0,
            nid,
        ])
    tray_counts = {k: v for k, v in env.tray.items() if v > 0}
    sol_path, _ = solver._solve_world_exact(world_nodes, tray_counts, max_states=max_states)
    if not sol_path:
        return None
    first_nid = remaining_ids[sol_path[0]]
    return next((i for i, c in enumerate(obs["cards"]) if c["_node_id"] == first_nid), None)


def _select_rl_action(obs, net, rng, temperature=0.0, worlds=6, shortlist_k=8, horizon=12, search_seed=0):
    cards = obs["cards"]
    tray = obs["tray"]
    hints = obs["hints"]
    blind_piles = obs["blind_piles"]
    mem_stats = obs["memory_stats"]

    n_cards = len(cards)
    legal = [i for i, c in enumerate(cards) if solver.add_card(tray, c["kind"]).total() < 7]
    if not legal:
        return None, None, None

    tray_counts = {k: v for k, v in tray.items() if v > 0}
    non_fatal = [i for i in legal if solver._after_tray_stats(tray_counts, cards[i]["kind"])[1] < 6]
    pool_legal = non_fatal if non_fatal else legal
    safe_cont = [i for i in pool_legal if solver._has_next_legal_continuation(cards, tray_counts, hints, i)]
    any_next_legal = bool(safe_cont)
    if safe_cont:
        pool_legal = safe_cont

    if len(pool_legal) == 1:
        idx = pool_legal[0]
        gvec, cvecs = ml_model.extract_features(cards, tray, hints, mem_stats, blind_piles)
        pi = np.zeros(n_cards, dtype=np.float32)
        pi[idx] = 1.0
        return idx, (gvec, cvecs, pi, idx), 0.5

    chains = solver.unlock_paths(cards, tray, hints, max_depth=10, beam_width=36) if hints else {}
    gvec, cvecs = ml_model.extract_features(cards, tray, hints, mem_stats, blind_piles, chains=chains)

    # Check exact endgame backtracking when uncertainty is gone.
    exact_move = solver.solve_endgame(cards, tray, hints=hints, blind_piles=blind_piles)
    if exact_move is not None:
        exact_card = exact_move["card"]
        idx = next((i for i, c in enumerate(cards) if c is exact_card or (c["x"], c["y"], c["kind"]) == (exact_card["x"], exact_card["y"], exact_card["kind"])), None)
        if idx is not None and idx in pool_legal:
            pi = np.zeros(n_cards, dtype=np.float32)
            pi[idx] = 0.90
            rem = [j for j in pool_legal if j != idx]
            for j in rem:
                pi[j] = 0.10 / len(rem)
            return idx, (gvec, cvecs, pi, idx), 1.0

    # Immediate 2->3 clears, stranded tray=1 finishes, and Reserve-Buffer guarded visible triples.
    vis_counts = Counter(c["kind"] for c in cards)
    tray_total = tray.total()
    imm_clears = [i for i in pool_legal if tray.get(cards[i]["kind"], 0) == 2]
    all_shallow_kind = {}
    for c in cards:
        k = c["kind"]
        is_deep = (
            float(c.get("stack_depth", 0.0)) >= 1.5
            or int(c.get("blind_pile_len", 0)) > 0
        )
        all_shallow_kind[k] = all_shallow_kind.get(k, True) and (not is_deep)
    guaranteed = [
        i for i in pool_legal
        if vis_counts[cards[i]["kind"]] + tray[cards[i]["kind"]] >= 3
        and tray_total - tray[cards[i]["kind"]] <= 4
    ]
    urgent_triples = imm_clears or [
        i for i in guaranteed
        if tray[cards[i]["kind"]] >= 1
        or tray_total >= 4
        or not (tray_total <= 2 and n_cards > 6 and all_shallow_kind.get(cards[i]["kind"], False))
    ]
    if urgent_triples:
        idx = max(
            urgent_triples,
            key=lambda i: (
                tray[cards[i]["kind"]],
                chains[i]["triples_cleared"] if (i in chains and chains[i]["peak"] <= 5) else 0,
                cards[i].get("stack_depth", 0.0) + cards[i].get("blind_pile_len", 0) * 0.45,
                vis_counts[cards[i]["kind"]],
            ),
        )
        pi = np.zeros(n_cards, dtype=np.float32)
        pi[idx] = 0.88
        rem = [j for j in pool_legal if j != idx]
        for j in rem:
            pi[j] = 0.12 / len(rem)
        v_est = 0.72
        if net is not None:
            _, _, v_est, _ = net.forward_with_cache(gvec, cvecs)
        if not any_next_legal:
            v_est = min(float(v_est), 0.04)
        return idx, (gvec, cvecs, pi, idx), float(v_est)

    b = solver.belief_search(
        cards, tray, hints=hints, blind_piles=blind_piles, memory_stats=mem_stats,
        chains=chains, model=net, worlds=worlds, shortlist_k=shortlist_k,
        horizon=horizon, seed=search_seed,
    )
    pi_search = np.array(b["pi_search"], dtype=np.float32)
    v_search = float(b["v_search"])

    # Boost safe deterministic unlock chains cleanly in search distribution when applicable.
    if chains:
        best_chain_idx = min(
            chains.keys(),
            key=lambda i: (0 if chains[i]["peak"] <= 5 else 1, -chains[i]["triples_cleared"], chains[i]["quality"]),
        )
        if best_chain_idx in pool_legal and chains[best_chain_idx]["peak"] <= 5:
            pi_search[best_chain_idx] += 0.22 * min(3, chains[best_chain_idx]["triples_cleared"])
            s = float(pi_search.sum())
            if s > 0:
                pi_search /= s

    if temperature > 1e-3:
        probs = np.power(np.maximum(pi_search, 1e-8), 1.0 / temperature)
        for i in range(n_cards):
            if i not in pool_legal:
                probs[i] = 0.0
        total_p = float(probs.sum())
        if total_p > 0:
            probs /= total_p
            pick = int(rng.choices(range(n_cards), weights=probs.tolist(), k=1)[0])
        else:
            pick = rng.choice(pool_legal)
    else:
        cands = b.get("candidates", {})
        eligible = [k for k in cands.keys() if k in pool_legal]
        if eligible:
            pick = max(eligible, key=lambda i: (cands[i]["search_score"], pi_search[i]))
        else:
            pick = max(pool_legal, key=lambda i: float(pi_search[i]))

    return pick, (gvec, cvecs, pi_search, pick), v_search


def _play_rl_episode(args):
    arch, diff, seed, weights_dict, hidden_dim, temperature, oracle_prob = args[:7]
    metadata = args[7] if len(args) > 7 else None
    solvable = bool(args[8]) if len(args) > 8 else True
    rng = Random(seed)
    net = _make_worker_net(weights_dict, hidden_dim, metadata)
    env = game_env.TileMatchEnv(archetype=arch, difficulty=diff, seed=seed, solvable=solvable)
    obs = env.observe()
    oracle_pos = {nid: pos for pos, nid in enumerate(env.oracle_order or ())}
    use_oracle = solvable and bool(oracle_pos) and oracle_prob > 0.0 and rng.random() < oracle_prob

    traj = []
    cleared_triples = 0
    endgame_exact_used = False
    while not env.done:
        cards, tray, hints = obs["cards"], obs["tray"], obs["hints"]
        legal = env.legal_card_indices(obs)
        if not legal:
            break
        tray_counts = {k: v for k, v in tray.items() if v > 0}
        tray_before = tray.total()
        non_fatal = [i for i in legal if solver._after_tray_stats(tray_counts, cards[i]["kind"])[1] < 6]
        pool_legal = non_fatal if non_fatal else legal
        safe_cont = [i for i in pool_legal if solver._has_next_legal_continuation(cards, tray_counts, hints, i)]
        state_dead = not safe_cont
        dead_alts = [i for i in legal if not solver._has_next_legal_continuation(cards, tray_counts, hints, i)]

        rem_tiles = len(env.nodes) - len(env.removed)
        exact_pick = None
        if not use_oracle and not state_dead and rem_tiles <= 33 and (endgame_exact_used or rng.random() < 0.85):
            exact_pick = _solve_env_exact_endgame(env, obs, max_states=500)
            if exact_pick is not None:
                endgame_exact_used = True

        active_pool = safe_cont if safe_cont else pool_legal
        if exact_pick is not None and exact_pick in active_pool:
            chains = solver.unlock_paths(cards, tray, hints, max_depth=8, beam_width=24) if hints else {}
            gvec, cvecs = ml_model.extract_features(
                cards, tray, hints, obs["memory_stats"], obs["blind_piles"], chains=chains
            )
            pick = exact_pick
            pi = np.zeros(len(cards), dtype=np.float32)
            pi[pick] = 0.88
            other = [j for j in active_pool if j != pick]
            if other:
                for j in other:
                    pi[j] = 0.12 / len(other)
            else:
                pi[pick] = 1.0
            v_est = 0.96
        elif use_oracle and oracle_pos:
            chains = solver.unlock_paths(cards, tray, hints, max_depth=8, beam_width=24) if hints else {}
            gvec, cvecs = ml_model.extract_features(
                cards, tray, hints, obs["memory_stats"], obs["blind_piles"], chains=chains
            )
            pick = min(active_pool, key=lambda i: oracle_pos.get(cards[i]["_node_id"], 10**6))
            pi = np.zeros(len(cards), dtype=np.float32)
            pi[pick] = 0.85
            other = [j for j in active_pool if j != pick]
            if other:
                for j in other:
                    pi[j] = 0.15 / len(other)
            else:
                pi[pick] = 1.0
            v_est = 0.85
        else:
            pick, feat_row, v_est = _select_rl_action(
                obs, net, rng, temperature=temperature, worlds=5, shortlist_k=8, horizon=12,
                search_seed=seed * 131 + env.steps,
            )
            if pick is None:
                break
            gvec, cvecs, pi, _ = feat_row

        _, a_dist, a_pairs, _ = solver._after_tray_stats(tray_counts, cards[pick]["kind"])
        dead_sample_idx = rng.choice(dead_alts) if (dead_alts and tray_before >= 5) else None
        obs, _, _, info = env.step(pick, obs)
        cleared_now = bool(info.get("cleared"))
        if cleared_now:
            cleared_triples += 1
        traj.append((gvec, cvecs, pi, pick, v_est, cleared_now, a_dist, a_pairs, tray_before, state_dead, dead_sample_idx))

    outcome = 1.0 if env.won else 0.0
    total_triples = max(1, len(env.nodes) // 3)
    progress_score = cleared_triples / total_triples
    samples = []
    total_steps = max(1, len(traj))
    for t, (gvec, cvecs, pi, action_idx, v_est, cleared_now, a_dist, a_pairs, tray_before, state_dead, dead_sample_idx) in enumerate(traj):
        progress = (t + 1) / total_steps
        rem_steps = len(traj) - t
        if outcome >= 0.5:
            v_target = min(0.98, max(0.02, 0.88 * outcome + 0.10 * v_est))
            q_target = min(0.98, max(0.02, 0.90 * outcome + 0.08 * v_est))
        else:
            if state_dead or a_dist >= 6 or (tray_before >= 5 and (rem_steps <= 6 or not solvable)):
                v_target = 0.02
                q_target = 0.02
            else:
                decay = max(0.0, 1.0 - (progress ** 0.85))
                danger_pen = 0.18 if (a_dist == 5 and a_pairs == 0) else 0.0
                v_target = max(0.02, min(0.50, 0.35 * decay * min(v_est, 0.75) - danger_pen))
                clear_bonus = 0.05 if cleared_now else 0.0
                q_target = max(0.02, min(0.55, 0.25 * progress_score * (1.0 - progress) + 0.20 * decay * min(v_est, 0.75) + clear_bonus - danger_pen))
        pi_w = 1.0 if outcome >= 0.5 else 0.0
        samples.append((gvec, cvecs, pi, action_idx, float(v_target), float(q_target), pi_w))
        if dead_sample_idx is not None:
            samples.append((gvec, cvecs, pi, dead_sample_idx, float(v_target), 0.02, 0.0))
    return env.won, cleared_triples, env.steps, samples


def _eval_rl_only_task(args):
    arch, diff, seed, weights_dict, hidden_dim = args[:5]
    metadata = args[5] if len(args) > 5 else None
    solvable = bool(args[6]) if len(args) > 6 else True
    net = _make_worker_net(weights_dict, hidden_dim, metadata)
    rng = Random(seed)
    env = game_env.TileMatchEnv(archetype=arch, difficulty=diff, seed=seed, solvable=solvable)
    obs = env.observe()
    c_rl = 0
    while not env.done:
        pick, _, _ = _select_rl_action(
            obs, net, rng, temperature=0.0, worlds=6, shortlist_k=8, horizon=12,
            search_seed=seed * 97 + env.steps,
        )
        if pick is None:
            break
        obs, _, _, info = env.step(pick, obs)
        if info.get("cleared"):
            c_rl += 1
    return arch, env.won, c_rl


def _eval_baseline_task(args):
    arch, diff, seed = args[:3]
    solvable = bool(args[3]) if len(args) > 3 else True
    env_n = game_env.TileMatchEnv(archetype=arch, difficulty=diff, seed=seed, solvable=solvable)
    obs = env_n.observe()
    cn = 0
    while not env_n.done:
        cards, tray = obs["cards"], obs["tray"]
        counts = Counter(c["kind"] for c in cards)
        legal = env_n.legal_card_indices(obs)
        if not legal:
            break
        pick = max(legal, key=lambda i: (
            counts[cards[i]["kind"]] + tray[cards[i]["kind"]] >= 3
            and tray.total() - tray[cards[i]["kind"]] <= 4,
            tray[cards[i]["kind"]],
            counts[cards[i]["kind"]],
            -i,
        ))
        obs, _, _, info = env_n.step(pick, obs)
        if info.get("cleared"):
            cn += 1

    env_h = game_env.TileMatchEnv(archetype=arch, difficulty=diff, seed=seed, solvable=solvable)
    obs = env_h.observe()
    ch = 0
    while not env_h.done:
        cards, tray, hints = obs["cards"], obs["tray"], obs["hints"]
        l1_hints = [h for h in hints if h.get("layer", 1) == 1]
        paths = solver.unlock_paths(cards, tray, l1_hints, max_depth=5, beam_width=24) if l1_hints else {}
        paths = {k: v for k, v in paths.items() if len(v.get("path", ())) <= 5}
        move = solver.choose_move(
            cards, tray, minimum=0.55, scores=(), hints=l1_hints, allow_unlock=True, paths=paths
        )
        if move is None:
            ranks = solver.simulation_scores(cards, tray, l1_hints, trials=8, horizon=7, use_model=False)
            for r in ranks:
                r["dark_reveals"] = [h for h in l1_hints if r["index"] in h.get("blockers", ())]
                if r["index"] in paths:
                    r["unlock"] = paths[r["index"]]
            if ranks:
                best = ranks[0]
                if paths and any("unlock" in r for r in ranks):
                    pick_r = min((r for r in ranks if "unlock" in r), key=lambda r: (r["unlock"]["quality"], -r["score"]))
                    move = {"card": pick_r["card"]}
                elif best["score"] >= 0.55:
                    move = {"card": best["card"]}
                else:
                    probes = [r for r in ranks if r["after_slots"] <= 4]
                    move = {"card": (probes[0] if probes else best)["card"]}
        if move is None:
            legal = env_h.legal_card_indices(obs)
            if not legal:
                break
            idx = legal[0]
        else:
            c = move["card"]
            idx = next(i for i, x in enumerate(cards) if x["_node_id"] == c["_node_id"])
        obs, _, _, info = env_h.step(idx, obs)
        if info.get("cleared"):
            ch += 1
    return arch, (env_n.won, cn), (env_h.won, ch)


def _eval_arena_task(args):
    arch, diff, seed, weights_dict, hidden_dim = args[:5]
    metadata = args[5] if len(args) > 5 else None
    solvable = bool(args[6]) if len(args) > 6 else True
    _, (wn, cn), (wh, ch) = _eval_baseline_task((arch, diff, seed, solvable))
    _, wr, cr = _eval_rl_only_task((arch, diff, seed, weights_dict, hidden_dim, metadata, solvable))
    return arch, (wn, cn), (wh, ch), (wr, cr)


def _can_spawn_workers():
    main_file = getattr(sys.modules.get("__main__"), "__file__", None)
    return bool(main_file) and main_file not in ("<stdin>", "<string>") and Path(main_file).exists()


def run_arena(net, archetypes, episodes=40, seed=1000, workers=None, cached_baselines=None,
              solvable=True, diffs=("medium", "hard")):
    tasks = []
    weights_dict = {k: v for k, v in net.params.items()} if net is not None else None
    hidden_dim = net.hidden_dim if net is not None else ml_model.HIDDEN_DIM
    metadata = dict(net.metadata) if net is not None else None
    for idx in range(episodes):
        arch = archetypes[idx % len(archetypes)]
        diff = diffs[(idx // len(archetypes)) % len(diffs)]
        tasks.append((arch, diff, seed + idx * 17, weights_dict, hidden_dim, metadata, solvable))

    if workers is None:
        workers = min(8, os.cpu_count() or 1)
    if not _can_spawn_workers():
        workers = 1
    if cached_baselines is None:
        if workers > 1 and len(tasks) >= 8:
            with ProcessPoolExecutor(max_workers=workers) as pool:
                rows = list(pool.map(_eval_arena_task, tasks))
        else:
            rows = [_eval_arena_task(t) for t in tasks]
    else:
        if workers > 1 and len(tasks) >= 8:
            with ProcessPoolExecutor(max_workers=workers) as pool:
                rl_rows = list(pool.map(_eval_rl_only_task, tasks))
        else:
            rl_rows = [_eval_rl_only_task(t) for t in tasks]
        rows = [
            (arch, base[1], base[2], (wr, cr))
            for base, (arch, wr, cr) in zip(cached_baselines, rl_rows)
        ]

    by_arch = {
        a: {"count": 0, "naive_wins": 0, "heuristic_wins": 0, "rl_wins": 0,
            "naive_triples": 0, "heuristic_triples": 0, "rl_triples": 0}
        for a in archetypes
    }
    for arch, (wn, cn), (wh, ch), (wr, cr) in rows:
        rec = by_arch[arch]
        rec["count"] += 1
        rec["naive_wins"] += int(wn)
        rec["heuristic_wins"] += int(wh)
        rec["rl_wins"] += int(wr)
        rec["naive_triples"] += cn
        rec["heuristic_triples"] += ch
        rec["rl_triples"] += cr

    total = max(1, len(rows))
    naive_wins = sum(r["naive_wins"] for r in by_arch.values())
    heur_wins = sum(r["heuristic_wins"] for r in by_arch.values())
    rl_wins = sum(r["rl_wins"] for r in by_arch.values())

    formatted_arch = {}
    for arch, rec in by_arch.items():
        cnt = max(1, rec["count"])
        formatted_arch[arch] = {
            "episodes": rec["count"],
            "naive_win_rate": round(rec["naive_wins"] / cnt, 4),
            "heuristic_win_rate": round(rec["heuristic_wins"] / cnt, 4),
            "rl_win_rate": round(rec["rl_wins"] / cnt, 4),
            "avg_rl_triples": round(rec["rl_triples"] / cnt, 2),
        }

    return {
        "episodes": len(rows),
        "naive_win_rate": round(naive_wins / total, 4),
        "heuristic_win_rate": round(heur_wins / total, 4),
        "rl_win_rate": round(rl_wins / total, 4),
        "results": {
            "naive_greedy": {
                "wins": naive_wins,
                "win_rate": round(naive_wins / total, 4),
                "avg_triples": round(sum(r["naive_triples"] for r in by_arch.values()) / total, 2),
            },
            "heuristic": {
                "wins": heur_wins,
                "win_rate": round(heur_wins / total, 4),
                "avg_triples": round(sum(r["heuristic_triples"] for r in by_arch.values()) / total, 2),
            },
            "rl_model": {
                "wins": rl_wins,
                "win_rate": round(rl_wins / total, 4),
                "avg_triples": round(sum(r["rl_triples"] for r in by_arch.values()) / total, 2),
            },
        },
        "by_archetype": formatted_arch,
    }


def _train_on_buffer(net, replay_buffer, rng, epochs=4, batch_size=64, lr=1.5e-3):
    if not replay_buffer:
        return 0.0
    indices = list(range(len(replay_buffer)))
    total_loss = 0.0
    steps = 0
    for epoch in range(epochs):
        rng.shuffle(indices)
        for start in range(0, len(indices), batch_size):
            batch_idx = indices[start:start + batch_size]
            batch = [replay_buffer[i] for i in batch_idx]
            loss = net.train_batch(batch, lr=lr)
            total_loss += loss
            steps += 1
    return round(total_loss / max(1, steps), 4)


def _emit(payload, as_json):
    if as_json:
        print(json.dumps(payload, ensure_ascii=False), flush=True)
    else:
        event = payload.get("event")
        if event == "start":
            print(f"[RL] Start: iterations={payload['iterations']} episodes={payload['episodes']} workers={payload['workers']}", flush=True)
        elif event == "bootstrap":
            print(f"[RL] Bootstrap: samples={payload['samples']} loss={payload['loss']:.4f} ({payload['elapsed_s']:.1f}s)", flush=True)
        elif event == "iteration":
            a = payload["arena"]
            print(
                f"[RL] Iter {payload['iteration']}/{payload['totalIterations']}: "
                f"selfplay={payload['selfplay_win_rate']*100:.1f}% loss={payload['loss']:.4f} "
                f"arena(RL={a['rl_win_rate']*100:.1f}% vs Heur={a['heuristic_win_rate']*100:.1f}% "
                f"vs Naive={a['naive_win_rate']*100:.1f}%) promoted={payload['promoted']} ({payload['elapsed_s']:.1f}s)",
                flush=True,
            )
        elif event == "done":
            print(f"[RL] Done: best_arena_win_rate={payload['best_arena_win_rate']*100:.1f}% saved={payload['weights']}", flush=True)


def train(iterations=5, episodes=64, archetypes=None, seed=42, out_path=ml_model.DEFAULT_WEIGHTS_PATH,
          weights_path=None, emit_json=False, workers=None, fresh=False, records_dir=None):
    t_start = time.perf_counter()
    archetypes = archetypes or list(game_env.ARCHETYPES)
    workers = workers or min(8, os.cpu_count() or 1)
    if not _can_spawn_workers():
        workers = 1
    rng = Random(seed)

    warm_source = None
    if not fresh:
        if weights_path and Path(weights_path).exists():
            warm_source = Path(weights_path)
        elif Path(out_path).exists():
            warm_source = Path(out_path)
    loaded_existing = ml_model.PolicyValueNet.load(warm_source) if warm_source else None
    net = loaded_existing.copy() if loaded_existing is not None else ml_model.PolicyValueNet(
        hidden_dim=ml_model.HIDDEN_DIM, seed=seed
    )

    _emit({
        "event": "start",
        "iterations": iterations,
        "episodes": episodes,
        "archetypes": archetypes,
        "workers": workers,
        "warm_start": loaded_existing is not None,
    }, emit_json)

    replay_buffer = []
    hard_pool = []
    max_buffer = 18000
    diffs_train = ("easy", "medium", "hard", "medium", "hard")

    def collect_episodes(ep_count, ep_seed_base, current_net, temperature, oracle_prob, extra_tasks=()):
        w_dict = {k: v for k, v in current_net.params.items()} if current_net is not None else None
        h_dim = current_net.hidden_dim if current_net is not None else ml_model.HIDDEN_DIM
        meta = dict(current_net.metadata) if current_net is not None else None
        tasks = []
        for idx in range(ep_count):
            arch = archetypes[idx % len(archetypes)]
            diff = diffs_train[(idx // len(archetypes)) % len(diffs_train)]
            is_solvable = False if (idx % 4 == 3) else True
            if not is_solvable and diff == "easy":
                diff = "medium"
            tasks.append((arch, diff, ep_seed_base + idx * 13, w_dict, h_dim, temperature, oracle_prob, meta, is_solvable))
        for h_arch, h_diff, h_seed, h_ora in extra_tasks:
            tasks.append((h_arch, h_diff, h_seed, w_dict, h_dim, max(0.15, temperature * 0.6), h_ora, meta, True))
        if workers > 1 and len(tasks) >= 8:
            with ProcessPoolExecutor(max_workers=workers) as pool:
                rows = list(pool.map(_play_rl_episode, tasks))
        else:
            rows = [_play_rl_episode(t) for t in tasks]
        return tasks, rows

    # --- Bootstrap / Seed Buffer Stage ---
    t_boot = time.perf_counter()
    boot_episodes = episodes if episodes < 16 else max(50, min(90, episodes))
    boot_net = loaded_existing if loaded_existing is not None else None
    boot_tasks, boot_results = collect_episodes(
        boot_episodes, seed + 10000, boot_net,
        temperature=0.35, oracle_prob=0.25 if loaded_existing is not None else 0.55,
    )
    boot_samples = []
    for task_info, (won, _, _, samples) in zip(boot_tasks, boot_results):
        boot_samples.extend(samples)
        if not won:
            hard_pool.append((task_info[0], task_info[1], task_info[2]))
    replay_buffer.extend(boot_samples)
    # Mix real-board Flight Recorder Hard-Mining samples when available.
    real_dir = Path(records_dir) if records_dir else (Path(__file__).resolve().with_name("records"))
    if real_dir.exists():
        try:
            import replay_arena
            real_samples = replay_arena.mine_recorded_samples(real_dir, max_samples=600)
            if real_samples:
                replay_buffer.extend(real_samples)
        except Exception:
            pass
    if len(replay_buffer) > max_buffer:
        replay_buffer = replay_buffer[-max_buffer:]
    boot_loss = _train_on_buffer(net, replay_buffer, rng, epochs=5 if loaded_existing is not None else 8,
                                 batch_size=64, lr=1.0e-3 if loaded_existing is not None else 2.0e-3)
    _emit({
        "event": "bootstrap",
        "samples": len(boot_samples),
        "loss": boot_loss,
        "elapsed_s": round(time.perf_counter() - t_boot, 2),
    }, emit_json)

    step_unit = max(1, len(archetypes))
    arena_episodes = max(step_unit, min(30, max(10, episodes // 2))) if episodes < 16 else max(30, min(50, (episodes // step_unit) * step_unit))
    diffs_arena = ("medium", "hard")
    base_tasks = [
        (archetypes[idx % len(archetypes)], diffs_arena[(idx // len(archetypes)) % len(diffs_arena)], seed + 90000 + idx * 17)
        for idx in range(arena_episodes)
    ]
    if workers > 1 and len(base_tasks) >= 8:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            cached_baselines = list(pool.map(_eval_baseline_task, base_tasks))
    else:
        cached_baselines = [_eval_baseline_task(t) for t in base_tasks]

    # Protect existing checkpoint: evaluate loaded checkpoint as incumbent when warm-starting,
    # and never overwrite out_path until a candidate achieves >= incumbent_score.
    out_file = Path(out_path)
    incumbent_existing = None
    if not fresh and out_file.exists():
        if warm_source and warm_source.resolve() == out_file.resolve():
            incumbent_existing = loaded_existing
        else:
            incumbent_existing = ml_model.PolicyValueNet.load(out_file)

    saved_to_out = False
    if loaded_existing is not None:
        best_net = loaded_existing
        best_arena = run_arena(
            best_net, archetypes, episodes=arena_episodes, seed=seed + 90000,
            workers=workers, cached_baselines=cached_baselines,
        )
        best_score = best_arena["rl_win_rate"]
        if incumbent_existing is not None and incumbent_existing is not loaded_existing:
            inc_arena = run_arena(
                incumbent_existing, archetypes, episodes=arena_episodes, seed=seed + 90000,
                workers=workers, cached_baselines=cached_baselines,
            )
            incumbent_score = inc_arena["rl_win_rate"]
        else:
            incumbent_score = best_score

        # Also evaluate the warm-bootstrapped candidate once against incumbent.
        boot_cand_arena = run_arena(
            net, archetypes, episodes=arena_episodes, seed=seed + 90000,
            workers=workers, cached_baselines=cached_baselines,
        )
        if boot_cand_arena["rl_win_rate"] > best_score:
            best_net = net.copy()
            best_score = boot_cand_arena["rl_win_rate"]
            best_arena = boot_cand_arena
            if incumbent_existing is None or best_score >= incumbent_score:
                best_net.save(out_path, metadata={
                    "iterations": int(best_net.metadata.get("iterations", 0)),
                    "episodes_trained": int(best_net.metadata.get("episodes_trained", 0)) + boot_episodes,
                    "best_arena_win_rate": best_score,
                    "archetype_win_rates": best_arena["by_archetype"],
                })
                saved_to_out = True
    else:
        best_net = net.copy()
        best_arena = run_arena(
            best_net, archetypes, episodes=arena_episodes, seed=seed + 90000,
            workers=workers, cached_baselines=cached_baselines,
        )
        best_score = best_arena["rl_win_rate"]
        incumbent_score = best_score
        if incumbent_existing is not None:
            inc_arena = run_arena(
                incumbent_existing, archetypes, episodes=arena_episodes, seed=seed + 90000,
                workers=workers, cached_baselines=cached_baselines,
            )
            incumbent_score = inc_arena["rl_win_rate"]
        if incumbent_existing is None or best_score >= incumbent_score:
            best_net.save(out_path, metadata={
                "iterations": int(best_net.metadata.get("iterations", 0)),
                "episodes_trained": boot_episodes,
                "best_arena_win_rate": best_score,
                "archetype_win_rates": best_arena["by_archetype"],
            })
            saved_to_out = True

    # --- Self-Play RL Iterations ---
    total_episodes = int(best_net.metadata.get("episodes_trained", 0)) if loaded_existing is not None else boot_episodes
    for it in range(1, iterations + 1):
        t_it = time.perf_counter()
        temp = max(0.15, 0.55 - 0.10 * (it - 1))
        lr = 1.6e-3 * (0.5 * (1.0 + np.cos(np.pi * (it - 1) / max(1, iterations))))
        lr = max(4e-4, float(lr))

        # Hard-failure replay mining: revisit a slice of recent lost boards with oracle-assisted recovery.
        mine_tasks = []
        if hard_pool and episodes >= 16:
            mine_cap = min(len(hard_pool), max(4, episodes // 4))
            sample_hard = rng.sample(hard_pool[-64:], mine_cap)
            for h_idx, (h_arch, h_diff, h_seed) in enumerate(sample_hard):
                mine_tasks.append((h_arch, h_diff, h_seed, 0.55 if (h_idx % 2 == 0) else 0.0))

        sp_tasks, all_results = collect_episodes(
            episodes, seed + it * 20000, best_net, temperature=temp, oracle_prob=0.0, extra_tasks=mine_tasks,
        )
        results = all_results[:episodes]
        total_episodes += len(all_results)
        sp_wins = sum(1 for won, _, _, _ in results if won)
        sp_win_rate = round(sp_wins / max(1, len(results)), 4)

        new_samples = []
        for task_info, (won, _, _, samples) in zip(sp_tasks, all_results):
            new_samples.extend(samples)
            if not won and len(hard_pool) < 256:
                hard_pool.append((task_info[0], task_info[1], task_info[2]))
        replay_buffer.extend(new_samples)
        if len(replay_buffer) > max_buffer:
            replay_buffer = replay_buffer[-max_buffer:]

        cand_net = best_net.copy()
        loss = _train_on_buffer(cand_net, replay_buffer, rng, epochs=4, batch_size=64, lr=lr)

        arena = run_arena(
            cand_net, archetypes, episodes=arena_episodes, seed=seed + 90000,
            workers=workers, cached_baselines=cached_baselines,
        )
        promoted = arena["rl_win_rate"] >= best_score
        if promoted:
            best_net = cand_net
            best_score = arena["rl_win_rate"]
            best_arena = arena
            if incumbent_existing is None or best_score >= incumbent_score:
                best_net.save(out_path, metadata={
                    "iterations": int(best_net.metadata.get("iterations", 0)) + 1,
                    "episodes_trained": total_episodes,
                    "best_arena_win_rate": best_score,
                    "archetype_win_rates": arena["by_archetype"],
                })
                saved_to_out = True

        _emit({
            "event": "iteration",
            "iteration": it,
            "totalIterations": iterations,
            "selfplay_win_rate": sp_win_rate,
            "samples": len(new_samples),
            "loss": loss,
            "promoted": promoted,
            "arena": arena,
            "elapsed_s": round(time.perf_counter() - t_it, 2),
        }, emit_json)

    if not out_file.exists():
        best_net.save(out_path, metadata={
            "iterations": int(best_net.metadata.get("iterations", 0)),
            "episodes_trained": total_episodes,
            "best_arena_win_rate": best_score,
            "archetype_win_rates": best_arena["by_archetype"],
        })
        saved_to_out = True

    summary = {
        "event": "done",
        "weights": str(out_path),
        "iterations": iterations,
        "episodes_trained": total_episodes,
        "best_arena_win_rate": best_score,
        "updated": saved_to_out,
        "arena": best_arena,
        "elapsed_s": round(time.perf_counter() - t_start, 2),
    }
    _emit(summary, emit_json)
    return summary


def main(argv=None):
    parser = argparse.ArgumentParser(description="Self-play RL trainer & Arena evaluator for 3D tile matching")
    parser.add_argument("--arena", action="store_true", help="Run A/B Arena benchmark instead of training")
    parser.add_argument("--stress", action="store_true", help="Run dual solvable=True & solvable=False hard stress benchmark")
    parser.add_argument("--iterations", type=int, default=4, help="Self-play RL iterations")
    parser.add_argument("--episodes", type=int, default=48, help="Episodes per iteration (or Arena total)")
    parser.add_argument("--archetypes", default="all", help="Comma-separated archetypes or 'all'")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument("--out", default=str(ml_model.DEFAULT_WEIGHTS_PATH), help="Output model_weights.npz path")
    parser.add_argument("--weights", default=None, help="Model weights path (defaults to --out when training or model_weights.npz for --arena)")
    parser.add_argument("--workers", type=int, default=0, help="Worker processes (0 = auto up to 8)")
    parser.add_argument("--fresh", action="store_true", help="Train from scratch instead of warm-starting existing weights")
    parser.add_argument("--records-dir", default=None, help="Optional Flight Recorder directory for real-board hard-mining")
    parser.add_argument("--json", action="store_true", help="Emit single-line JSON progress events")
    args = parser.parse_args(argv)

    archetypes = _parse_archetypes(args.archetypes)
    workers = args.workers if args.workers > 0 else min(8, os.cpu_count() or 1)

    if args.arena:
        t0 = time.perf_counter()
        arena_weights = args.weights or str(ml_model.DEFAULT_WEIGHTS_PATH)
        net = ml_model.PolicyValueNet.load(arena_weights)
        arena = run_arena(net, archetypes, episodes=args.episodes, seed=args.seed, workers=workers)
        payload = {
            "event": "arena",
            "model_loaded": net is not None,
            "weights": str(arena_weights),
            "archetypes": archetypes,
            "elapsed_s": round(time.perf_counter() - t0, 2),
            **arena,
        }
        if args.json:
            print(json.dumps(payload, ensure_ascii=False), flush=True)
        else:
            print(json.dumps(payload, ensure_ascii=False, indent=2), flush=True)
        return

    if args.stress:
        t0 = time.perf_counter()
        arena_weights = args.weights or str(ml_model.DEFAULT_WEIGHTS_PATH)
        net = ml_model.PolicyValueNet.load(arena_weights)
        half = max(len(archetypes), args.episodes // 2)
        hard_solv = run_arena(net, archetypes, episodes=half, seed=args.seed, workers=workers, solvable=True, diffs=("hard",))
        hard_rand = run_arena(net, archetypes, episodes=half, seed=args.seed + 5000, workers=workers, solvable=False, diffs=("hard",))
        payload = {
            "event": "stress",
            "model_loaded": net is not None,
            "weights": str(arena_weights),
            "archetypes": archetypes,
            "elapsed_s": round(time.perf_counter() - t0, 2),
            "hard_solvable": hard_solv,
            "hard_random_shuffle": hard_rand,
        }
        print(json.dumps(payload, ensure_ascii=False, indent=None if args.json else 2), flush=True)
        return

    warm = None if args.fresh else (
        args.weights if (args.weights and Path(args.weights).exists())
        else (args.out if Path(args.out).exists() else None)
    )
    train(
        iterations=args.iterations,
        episodes=args.episodes,
        archetypes=archetypes,
        seed=args.seed,
        out_path=args.out,
        weights_path=warm,
        emit_json=args.json,
        workers=workers,
        fresh=args.fresh,
        records_dir=args.records_dir,
    )


if __name__ == "__main__":
    main()
