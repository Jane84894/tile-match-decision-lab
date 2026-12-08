"""Pure-NumPy permutation-invariant Policy-Value neural network and feature extractor."""
from collections import Counter
import json
import os
from pathlib import Path
import tempfile

import numpy as np

GLOBAL_DIM = 28
CAND_DIM = 39
HIDDEN_DIM = 80
DEFAULT_WEIGHTS_PATH = Path(__file__).resolve().with_name("model_weights.npz")


def _sigmoid(x):
    x = np.clip(x, -30.0, 30.0)
    return 1.0 / (1.0 + np.exp(-x))


def _silu(x):
    s = _sigmoid(x)
    return x * s, s


def _silu_backward(grad_out, x, s):
    # d/dx [x * sigmoid(x)] = sigmoid(x) * (1 + x * (1 - sigmoid(x)))
    return grad_out * (s * (1.0 + x * (1.0 - s)))


def _log_softmax(logits, legal_mask):
    masked = np.where(legal_mask > 0.5, logits, -1e9)
    m = np.max(masked)
    shifted = masked - m
    exp = np.where(legal_mask > 0.5, np.exp(np.clip(shifted, -50.0, 0.0)), 0.0)
    s = max(float(np.sum(exp)), 1e-12)
    probs = exp / s
    log_probs = np.where(legal_mask > 0.5, shifted - np.log(s), -50.0)
    return probs, log_probs


def _layernorm_forward(x, gamma, beta, eps=1e-5):
    # x: (..., D)
    mean = x.mean(axis=-1, keepdims=True)
    diff = x - mean
    var = (diff * diff).mean(axis=-1, keepdims=True)
    inv_std = 1.0 / np.sqrt(var + eps)
    x_hat = diff * inv_std
    out = x_hat * gamma + beta
    cache = (x_hat, inv_std, gamma)
    return out, cache


def _layernorm_backward(grad_out, cache):
    x_hat, inv_std, gamma = cache
    d_gamma = np.sum(grad_out * x_hat, axis=tuple(range(grad_out.ndim - 1)))
    d_beta = np.sum(grad_out, axis=tuple(range(grad_out.ndim - 1)))
    dx_hat = grad_out * gamma
    d_dim = x_hat.shape[-1]
    mean_dx = dx_hat.mean(axis=-1, keepdims=True)
    mean_dx_xhat = (dx_hat * x_hat).mean(axis=-1, keepdims=True)
    dx = inv_std * (dx_hat - mean_dx - x_hat * mean_dx_xhat)
    return dx, d_gamma, d_beta


def extract_features(cards, tray, hints=(), memory_stats=None, blind_piles=(), chains=None):
    """Extract layout-agnostic, permutation-invariant global and per-candidate features."""
    n_cards = len(cards)
    if n_cards == 0:
        return np.zeros(GLOBAL_DIM, dtype=np.float32), np.zeros((0, CAND_DIM), dtype=np.float32)

    tray_total = int(tray.total()) if isinstance(tray, Counter) else int(sum(tray.values()))
    free_slots = max(0, 6 - tray_total)
    tray_pairs = sum(1 for v in tray.values() if v == 2)
    tray_singletons = sum(1 for v in tray.values() if v == 1)
    tray_distinct = sum(1 for v in tray.values() if v > 0)

    vis_counts = Counter(card["kind"] for card in cards)
    hint_weighted = Counter()
    l1_hints = 0
    l2_hints = 0
    l3_hints = 0
    l5_plus_hints = 0
    sum_unk_blockers = 0

    # Map each bright card to its L1 direct children and L2..L12 reachable dark descendants.
    l1_children = [[] for _ in range(n_cards)]
    l2_count_per_card = [0.0] * n_cards
    l3_count_per_card = [0.0] * n_cards
    l4_plus_per_card = [0.0] * n_cards
    n_hints = len(hints)
    hint_parent_cards = [set() for _ in range(n_hints)]

    for hi, hint in enumerate(hints):
        layer = int(hint.get("layer", 1))
        conf = float(hint.get("confidence", 0.85))
        unk_b = max(0, int(hint.get("unknown_blockers", 0)))
        eff_conf = conf * (0.82 ** min(8, unk_b))
        kind = hint["kind"]
        hint_weighted[kind] += eff_conf
        sum_unk_blockers += unk_b
        if layer == 1:
            l1_hints += 1
        elif layer == 2:
            l2_hints += 1
        else:
            l3_hints += 1
            if layer >= 5:
                l5_plus_hints += 1

        parents = hint.get("parent_nodes")
        if parents is None:
            parents = hint.get("blockers", ())
        bright_p = set()
        for p in parents:
            if isinstance(p, int):
                if 0 <= p < n_cards:
                    bright_p.add(p)
                    if layer == 1 and unk_b == 0:
                        l1_children[p].append((hi, hint))
                elif n_cards <= p < n_cards + n_hints:
                    bright_p.update(hint_parent_cards[p - n_cards])
        if not bright_p:
            for b in hint.get("blockers", ()):
                if isinstance(b, int) and 0 <= b < n_cards:
                    bright_p.add(b)
        hint_parent_cards[hi] = bright_p
        if layer == 2:
            for b in bright_p:
                l2_count_per_card[b] += eff_conf
        elif layer >= 3:
            for b in bright_p:
                l3_count_per_card[b] += eff_conf
            if layer >= 4:
                for b in bright_p:
                    l4_plus_per_card[b] += eff_conf

    blind_by_card = [0] * n_cards
    for i, card in enumerate(cards):
        blind_by_card[i] = int(card.get("blind_pile_len", 0))
    for bp in blind_piles:
        ci = bp.get("card_index")
        if isinstance(ci, int) and 0 <= ci < n_cards:
            blind_by_card[ci] = max(blind_by_card[ci], int(bp.get("count", 0)))

    depths = [float(card.get("stack_depth", card.get("cover", 0.0))) for card in cards]
    eff_depths = [
        depths[i] if (blind_by_card[i] == 0 or depths[i] >= 0.45 * blind_by_card[i]) else depths[i] + 0.45 * blind_by_card[i]
        for i in range(n_cards)
    ]
    max_depth = max(depths) if depths else 0.0
    max_h = max(eff_depths) if eff_depths else 0.0
    min_h = min(eff_depths) if eff_depths else 0.0
    mean_depth = sum(depths) / max(1, n_cards)
    std_depth = float(np.std(depths)) if n_cards > 1 else 0.0
    total_blind = sum(blind_by_card)
    shallow_count = sum(1 for d in depths if d < 0.35)

    active_vis_triples = sum(
        1 for kind, vc in vis_counts.items()
        if vc + tray.get(kind, 0) >= 3 and tray_total - tray.get(kind, 0) <= 4
    )
    immediate_clear_cards = sum(1 for card in cards if tray.get(card["kind"], 0) == 2)
    pair_synergy_cards = sum(1 for card in cards if tray.get(card["kind"], 0) == 1)

    all_known_kinds = set(vis_counts.keys()) | {k for k, v in tray.items() if v > 0} | set(hint_weighted.keys())
    mod3_rem_cnt = 0
    known_complete_cnt = 0
    for kind in all_known_kinds:
        tot = vis_counts.get(kind, 0) + tray.get(kind, 0) + int(round(hint_weighted.get(kind, 0.0)))
        if tot > 0 and tot % 3 != 0:
            mod3_rem_cnt += 1
        if tot >= 3:
            known_complete_cnt += 1

    chains = chains or {}
    max_chain_triples = max((p.get("triples_cleared", 1) for p in chains.values()), default=0)
    cleared_total = int(memory_stats.get("cleared_total", 0)) if memory_stats else 0
    cleared_counts = memory_stats.get("cleared_counts", {}) if memory_stats else {}

    global_vec = np.array([
        min(1.0, tray_total / 7.0),
        free_slots / 6.0,
        min(1.0, tray_pairs / 3.0),
        min(1.0, tray_singletons / 6.0),
        min(1.0, tray_distinct / 6.0),
        min(1.0, n_cards / 30.0),
        min(1.0, l1_hints / 20.0),
        min(1.0, l2_hints / 15.0),
        min(1.0, l3_hints / 10.0),
        min(1.0, total_blind / 25.0),
        min(1.0, max_depth / 8.0),
        min(1.0, mean_depth / 5.0),
        min(1.0, std_depth / 3.0),
        min(1.0, active_vis_triples / 5.0),
        min(1.0, immediate_clear_cards / 10.0),
        min(1.0, pair_synergy_cards / 10.0),
        min(1.0, len(chains) / 6.0),
        min(1.0, max_chain_triples / 5.0),
        shallow_count / max(1, n_cards),
        mod3_rem_cnt / max(1, len(all_known_kinds)),
        known_complete_cnt / max(1, len(all_known_kinds)),
        len(vis_counts) / max(1, n_cards),
        min(1.0, cleared_total / 90.0),
        1.0 if (total_blind == 0 and n_hints == 0 and n_cards <= 12) else 0.0,
        1.0 if (tray_distinct == 5 and tray_pairs == 0) else 0.0,
        min(1.0, max(0.0, max_h - min_h) / 6.0),
        min(1.0, l5_plus_hints / 12.0),
        min(1.0, (sum_unk_blockers / max(1, n_hints)) / 5.0),
    ], dtype=np.float32)

    cand_vecs = np.zeros((n_cards, CAND_DIM), dtype=np.float32)
    denom_depth = max(1e-3, max_depth)
    for i, card in enumerate(cards):
        kind = card["kind"]
        t_cnt = tray.get(kind, 0)
        after_slots = tray_total - 2 if t_cnt == 2 else tray_total + 1
        is_legal = 1.0 if after_slots < 7 else 0.0
        vis_same = vis_counts.get(kind, 0)
        known_same = vis_same + t_cnt + hint_weighted.get(kind, 0.0)
        comp_vis = 1.0 if (vis_same + t_cnt >= 3 and tray_total - t_cnt <= 4) else 0.0
        comp_mod3 = 1.0 if (known_same >= 2.6 and round(known_same) % 3 == 0) else 0.0
        depth = depths[i]
        blind_len = blind_by_card[i]
        cover = float(card.get("cover", 0.0))

        l1_rev = sum(float(h.get("confidence", 0.85)) for _, h in l1_children[i])
        dark_completes_pair = 0.0
        dark_synergy = 0.0
        for _, h in l1_children[i]:
            hk = h["kind"]
            hc = float(h.get("confidence", 0.85))
            # Check tray count AFTER picking card i (if hk == kind, t_cnt changes!).
            eff_t = ((t_cnt + 1) % 3) if hk == kind else tray.get(hk, 0)
            if eff_t == 2:
                dark_completes_pair = max(dark_completes_pair, hc)
                dark_synergy = max(dark_synergy, hc)
            elif eff_t == 1 or vis_counts.get(hk, 0) >= 2:
                dark_synergy = max(dark_synergy, 0.65 * hc)

        is_shallow_leaf = 1.0 if (comp_vis > 0.5 and depth < 0.35 and l1_rev == 0.0 and blind_len == 0) else 0.0

        plan = chains.get(i)
        if plan:
            has_chain = 1.0
            dag_triples = min(1.0, plan.get("triples_cleared", 1) / 4.0)
            dag_peak_safe = max(0.0, (7.0 - plan.get("peak", 6)) / 7.0)
            dag_len_inv = 1.0 / max(1, len(plan.get("chain_path", plan.get("path", (1,)))))
            dag_layers = min(1.0, plan.get("layers_reached", 1) / 3.0)
        else:
            has_chain = 0.0
            dag_triples = 0.0
            dag_peak_safe = 0.0
            dag_len_inv = 0.0
            dag_layers = 0.0

        # Post-move mobility: if picking this card opens dark reveals or clears slots, mobility rises.
        post_free = max(0, 6 - after_slots) / 6.0 if is_legal else 0.0
        # Does picking this card leave >=1 remaining triple on board?
        rem_vis_same = vis_same - 1
        post_known_triple = 1.0 if (
            t_cnt == 2 or rem_vis_same + t_cnt + 1 >= 3 or active_vis_triples >= (2 if comp_vis else 1)
        ) else 0.0
        prev_cleared = int(cleared_counts.get(str(kind), cleared_counts.get(kind, 0)))

        # DI-sheep slot-queue post-move state + SheepSolver danger & level-top features.
        after_distinct = tray_distinct + (1 if t_cnt == 0 else (-1 if t_cnt == 2 else 0))
        after_pairs = tray_pairs + (1 if t_cnt == 1 else (-1 if t_cnt == 2 else 0))
        after_singletons = tray_singletons + (1 if t_cnt == 0 else (-1 if t_cnt == 1 else 0))
        is_fatal_6_distinct = 1.0 if (after_slots >= 7 or after_distinct >= 6) else 0.0
        enters_5_singleton_danger = 1.0 if (after_distinct == 5 and after_pairs == 0) else 0.0
        needed_after = (3 - (t_cnt + 1)) % 3
        known_rem_after = max(0.0, (vis_same - 1) + hint_weighted.get(kind, 0.0))
        tray_match_visibility = 1.0 if needed_after == 0 else min(1.0, known_rem_after / needed_after)
        height_gap = (max_h - eff_depths[i]) / max(1.0, max_h) if max_h > 0.0 else 0.0
        zero_next_legal = 0.0
        if is_legal < 0.5:
            zero_next_legal = 1.0
        elif after_slots == 6:
            has_cont = False
            for j, c_next in enumerate(cards):
                if j == i:
                    continue
                nk = c_next["kind"]
                n_after_t = ((t_cnt + 1) % 3) if nk == kind else tray.get(nk, 0)
                if n_after_t == 2:
                    has_cont = True
                    break
            if not has_cont:
                for _, h in l1_children[i]:
                    hk = h["kind"]
                    n_after_t = ((t_cnt + 1) % 3) if hk == kind else tray.get(hk, 0)
                    if n_after_t == 2:
                        has_cont = True
                        break
            if not has_cont:
                zero_next_legal = 1.0

        cand_vecs[i] = (
            is_legal,
            1.0 if t_cnt == 0 else 0.0,
            1.0 if t_cnt == 1 else 0.0,
            1.0 if t_cnt == 2 else 0.0,
            min(1.0, after_slots / 7.0),
            (after_slots - tray_total + 2.0) / 3.0,
            min(1.0, vis_same / 6.0),
            min(1.0, known_same / 6.0),
            comp_vis,
            comp_mod3,
            1.0 if t_cnt == 1 else 0.0,
            1.0 if t_cnt == 0 else 0.0,
            is_shallow_leaf,
            min(1.0, depth / 8.0),
            depth / denom_depth if max_depth > 0 else 0.0,
            min(1.0, blind_len / 12.0),
            min(1.0, max(0.0, cover)),
            min(1.0, l1_rev / 4.0),
            min(1.0, l2_count_per_card[i] / 4.0),
            min(1.0, l3_count_per_card[i] / 4.0),
            dark_completes_pair,
            dark_synergy,
            has_chain,
            dag_triples,
            dag_peak_safe,
            dag_len_inv,
            dag_layers,
            post_free,
            post_known_triple,
            min(1.0, prev_cleared / 9.0),
            min(1.0, after_distinct / 6.0),
            min(1.0, after_pairs / 3.0),
            min(1.0, after_singletons / 6.0),
            is_fatal_6_distinct,
            enters_5_singleton_danger,
            tray_match_visibility,
            height_gap,
            zero_next_legal,
            min(1.0, l4_plus_per_card[i] / 4.0),
        )

    return global_vec, cand_vecs


class PolicyValueNet:
    """Permutation-invariant DeepSets + Residual MLP Policy-Value Network in pure NumPy."""

    def __init__(self, hidden_dim=HIDDEN_DIM, seed=42):
        self.hidden_dim = hidden_dim
        self.metadata = {
            "version": 3,
            "iterations": 0,
            "episodes_trained": 0,
            "best_arena_win_rate": 0.0,
            "archetype_win_rates": {},
        }
        self.params = self._init_params(hidden_dim, seed)
        self.adam_m = {k: np.zeros_like(v) for k, v in self.params.items()}
        self.adam_v = {k: np.zeros_like(v) for k, v in self.params.items()}
        self.step_count = 0

    @staticmethod
    def _init_params(H, seed):
        rng = np.random.default_rng(seed)

        def linear(in_d, out_d):
            scale = np.sqrt(2.0 / in_d)
            return rng.normal(0.0, scale, size=(in_d, out_d)).astype(np.float32)

        ctx_in = GLOBAL_DIM + 2 * H
        return {
            "W_c1": linear(CAND_DIM, H), "b_c1": np.zeros(H, dtype=np.float32),
            "ln_c1_g": np.ones(H, dtype=np.float32), "ln_c1_b": np.zeros(H, dtype=np.float32),
            "W_c2": linear(H, H), "b_c2": np.zeros(H, dtype=np.float32),
            "ln_c2_g": np.ones(H, dtype=np.float32), "ln_c2_b": np.zeros(H, dtype=np.float32),
            "W_g1": linear(ctx_in, H), "b_g1": np.zeros(H, dtype=np.float32),
            "ln_g1_g": np.ones(H, dtype=np.float32), "ln_g1_b": np.zeros(H, dtype=np.float32),
            "W_g2": linear(H, H), "b_g2": np.zeros(H, dtype=np.float32),
            "ln_g2_g": np.ones(H, dtype=np.float32), "ln_g2_b": np.zeros(H, dtype=np.float32),
            "W_f1": linear(3 * H, H), "b_f1": np.zeros(H, dtype=np.float32),
            "ln_f1_g": np.ones(H, dtype=np.float32), "ln_f1_b": np.zeros(H, dtype=np.float32),
            "W_pi": linear(H, 1), "b_pi": np.zeros(1, dtype=np.float32),
            "W_q": linear(H, 1), "b_q": np.zeros(1, dtype=np.float32),
            "W_v1": linear(H, H // 2), "b_v1": np.zeros(H // 2, dtype=np.float32),
            "W_v2": linear(H // 2, 1), "b_v2": np.zeros(1, dtype=np.float32),
        }

    def copy(self):
        clone = PolicyValueNet(hidden_dim=self.hidden_dim)
        clone.params = {k: v.copy() for k, v in self.params.items()}
        clone.adam_m = {k: v.copy() for k, v in self.adam_m.items()}
        clone.adam_v = {k: v.copy() for k, v in self.adam_v.items()}
        clone.step_count = self.step_count
        clone.metadata = json.loads(json.dumps(self.metadata))
        return clone

    def forward_with_cache(self, global_vec, cand_vecs):
        """Run forward pass on one state (global_vec [G], cand_vecs [N, C])."""
        p = self.params
        n = cand_vecs.shape[0]
        if n == 0:
            return np.zeros(0, dtype=np.float32), np.zeros(0, dtype=np.float32), 0.5, None

        # 1. Candidate encoder + residual
        z_c1 = cand_vecs @ p["W_c1"] + p["b_c1"]
        n_c1, ln_c1_c = _layernorm_forward(z_c1, p["ln_c1_g"], p["ln_c1_b"])
        h_c1, sig_c1 = _silu(n_c1)

        z_c2 = h_c1 @ p["W_c2"] + p["b_c2"]
        n_c2, ln_c2_c = _layernorm_forward(z_c2, p["ln_c2_g"], p["ln_c2_b"])
        h_c2, sig_c2 = _silu(n_c2)
        cand_emb = h_c1 + h_c2  # (N, H)

        # 2. Permutation-invariant set pooling
        pool_mean = cand_emb.mean(axis=0)  # (H,)
        pool_max_idx = np.argmax(cand_emb, axis=0)  # (H,)
        pool_max = cand_emb[pool_max_idx, np.arange(self.hidden_dim)]  # (H,)
        ctx_in = np.concatenate((global_vec, pool_mean, pool_max), axis=0)  # (G + 2H,)

        # 3. Context MLP + residual
        z_g1 = ctx_in @ p["W_g1"] + p["b_g1"]
        n_g1, ln_g1_c = _layernorm_forward(z_g1, p["ln_g1_g"], p["ln_g1_b"])
        h_g1, sig_g1 = _silu(n_g1)

        z_g2 = h_g1 @ p["W_g2"] + p["b_g2"]
        n_g2, ln_g2_c = _layernorm_forward(z_g2, p["ln_g2_g"], p["ln_g2_b"])
        h_g2, sig_g2 = _silu(n_g2)
        ctx = h_g1 + h_g2  # (H,)

        # 4. Pairwise fusion -> policy & action Q
        ctx_b = np.broadcast_to(ctx, cand_emb.shape)
        prod = cand_emb * ctx_b
        pair_in = np.concatenate((cand_emb, ctx_b, prod), axis=1)  # (N, 3H)
        z_f1 = pair_in @ p["W_f1"] + p["b_f1"]
        n_f1, ln_f1_c = _layernorm_forward(z_f1, p["ln_f1_g"], p["ln_f1_b"])
        pair_h, sig_f1 = _silu(n_f1)  # (N, H)

        pi_logits = (pair_h @ p["W_pi"] + p["b_pi"]).reshape(-1)  # (N,)
        q_logits = (pair_h @ p["W_q"] + p["b_q"]).reshape(-1)    # (N,)
        q_probs = _sigmoid(q_logits)

        # 5. State value V(s)
        z_v1 = ctx @ p["W_v1"] + p["b_v1"]
        h_v1, sig_v1 = _silu(z_v1)
        v_logit = float((h_v1 @ p["W_v2"] + p["b_v2"])[0])
        v_prob = float(_sigmoid(v_logit))

        cache = (
            global_vec, cand_vecs,
            z_c1, n_c1, sig_c1, ln_c1_c, h_c1,
            z_c2, n_c2, sig_c2, ln_c2_c, cand_emb,
            pool_max_idx, ctx_in,
            z_g1, n_g1, sig_g1, ln_g1_c, h_g1,
            z_g2, n_g2, sig_g2, ln_g2_c, ctx,
            pair_in, z_f1, n_f1, sig_f1, ln_f1_c, pair_h,
            pi_logits, q_logits, q_probs,
            z_v1, h_v1, sig_v1, v_logit, v_prob,
        )
        return pi_logits, q_probs, v_prob, cache

    def predict(self, cards, tray, hints=(), memory_stats=None, blind_piles=(), chains=None):
        """Fast inference returning policy probs, per-action Q win-probs, and state value V(s)."""
        global_vec, cand_vecs = extract_features(
            cards, tray, hints=hints, memory_stats=memory_stats, blind_piles=blind_piles, chains=chains
        )
        if cand_vecs.shape[0] == 0:
            return np.zeros(0, dtype=np.float32), np.zeros(0, dtype=np.float32), 0.5
        legal_mask = cand_vecs[:, 0]
        pi_logits, q_probs, v_prob, _ = self.forward_with_cache(global_vec, cand_vecs)
        pi_probs, _ = _log_softmax(pi_logits, legal_mask)
        return pi_probs, q_probs, v_prob

    def compute_sample_gradients(self, sample):
        """Compute exact analytical gradients for one training sample."""
        global_vec, cand_vecs, pi_target, action_idx, v_target, q_target = sample[:6]
        pi_weight = float(sample[6]) if len(sample) > 6 else 1.0
        legal_mask = cand_vecs[:, 0]
        pi_logits, q_probs, v_prob, cache = self.forward_with_cache(global_vec, cand_vecs)
        if cache is None or legal_mask.sum() < 0.5:
            return 0.0, None

        (
            _, _,
            _, n_c1, sig_c1, ln_c1_c, h_c1,
            _, n_c2, sig_c2, ln_c2_c, cand_emb,
            pool_max_idx, ctx_in,
            _, n_g1, sig_g1, ln_g1_c, h_g1,
            _, n_g2, sig_g2, ln_g2_c, ctx,
            pair_in, _, n_f1, sig_f1, ln_f1_c, pair_h,
            _, _, _,
            z_v1, h_v1, sig_v1, _, _,
        ) = cache
        p = self.params
        H = self.hidden_dim
        grads = {}

        pi_probs, log_probs = _log_softmax(pi_logits, legal_mask)
        loss_pi = -float(np.sum(pi_target * log_probs)) * pi_weight
        loss_v = -float(v_target * np.log(max(v_prob, 1e-7)) + (1.0 - v_target) * np.log(max(1.0 - v_prob, 1e-7)))
        qa = float(q_probs[action_idx])
        loss_q = -float(q_target * np.log(max(qa, 1e-7)) + (1.0 - q_target) * np.log(max(1.0 - qa, 1e-7)))
        total_loss = loss_pi + 0.70 * loss_v + 0.70 * loss_q

        # Backward through V head
        d_v_logit = 0.70 * (v_prob - v_target)
        grads["W_v2"] = h_v1[:, None] * d_v_logit
        grads["b_v2"] = np.array([d_v_logit], dtype=np.float32)
        d_h_v1 = (p["W_v2"].reshape(-1) * d_v_logit)
        d_z_v1 = _silu_backward(d_h_v1, z_v1, sig_v1)
        grads["W_v1"] = np.outer(ctx, d_z_v1)
        grads["b_v1"] = d_z_v1
        d_ctx = d_z_v1 @ p["W_v1"].T

        # Backward through pi & Q heads
        d_pi_logits = np.where(legal_mask > 0.5, (pi_probs - pi_target) * pi_weight, 0.0).astype(np.float32)
        d_q_logits = np.zeros_like(q_probs)
        d_q_logits[action_idx] = 0.70 * (qa - q_target)

        grads["W_pi"] = pair_h.T @ d_pi_logits[:, None]
        grads["b_pi"] = np.array([d_pi_logits.sum()], dtype=np.float32)
        grads["W_q"] = pair_h.T @ d_q_logits[:, None]
        grads["b_q"] = np.array([d_q_logits.sum()], dtype=np.float32)

        d_pair_h = d_pi_logits[:, None] @ p["W_pi"].T + d_q_logits[:, None] @ p["W_q"].T
        d_n_f1 = _silu_backward(d_pair_h, n_f1, sig_f1)
        d_z_f1, grads["ln_f1_g"], grads["ln_f1_b"] = _layernorm_backward(d_n_f1, ln_f1_c)
        grads["W_f1"] = pair_in.T @ d_z_f1
        grads["b_f1"] = d_z_f1.sum(axis=0)
        d_pair_in = d_z_f1 @ p["W_f1"].T

        d_cand_a = d_pair_in[:, :H]
        d_ctx_b = d_pair_in[:, H:2 * H]
        d_prod = d_pair_in[:, 2 * H:]
        d_cand_emb = d_cand_a + d_prod * ctx[None, :]
        d_ctx = d_ctx + d_ctx_b.sum(axis=0) + (d_prod * cand_emb).sum(axis=0)

        # Backward through context MLP + residual
        d_h_g1 = d_ctx.copy()
        d_n_g2 = _silu_backward(d_ctx, n_g2, sig_g2)
        d_z_g2, grads["ln_g2_g"], grads["ln_g2_b"] = _layernorm_backward(d_n_g2, ln_g2_c)
        grads["W_g2"] = np.outer(h_g1, d_z_g2)
        grads["b_g2"] = d_z_g2
        d_h_g1 = d_h_g1 + (d_z_g2 @ p["W_g2"].T)

        d_n_g1 = _silu_backward(d_h_g1, n_g1, sig_g1)
        d_z_g1, grads["ln_g1_g"], grads["ln_g1_b"] = _layernorm_backward(d_n_g1, ln_g1_c)
        grads["W_g1"] = np.outer(ctx_in, d_z_g1)
        grads["b_g1"] = d_z_g1
        d_ctx_in = d_z_g1 @ p["W_g1"].T

        d_pool_mean = d_ctx_in[GLOBAL_DIM:GLOBAL_DIM + H]
        d_pool_max = d_ctx_in[GLOBAL_DIM + H:]
        n = cand_vecs.shape[0]
        d_cand_emb = d_cand_emb + (d_pool_mean[None, :] / n)
        d_cand_emb[pool_max_idx, np.arange(H)] += d_pool_max

        # Backward through candidate encoder + residual
        d_h_c1 = d_cand_emb.copy()
        d_n_c2 = _silu_backward(d_cand_emb, n_c2, sig_c2)
        d_z_c2, grads["ln_c2_g"], grads["ln_c2_b"] = _layernorm_backward(d_n_c2, ln_c2_c)
        grads["W_c2"] = h_c1.T @ d_z_c2
        grads["b_c2"] = d_z_c2.sum(axis=0)
        d_h_c1 = d_h_c1 + (d_z_c2 @ p["W_c2"].T)

        d_n_c1 = _silu_backward(d_h_c1, n_c1, sig_c1)
        d_z_c1, grads["ln_c1_g"], grads["ln_c1_b"] = _layernorm_backward(d_n_c1, ln_c1_c)
        grads["W_c1"] = cand_vecs.T @ d_z_c1
        grads["b_c1"] = d_z_c1.sum(axis=0)

        return total_loss, grads

    def train_batch(self, batch, lr=1.5e-3, weight_decay=1e-4, grad_clip=1.0):
        """Accumulate gradients over a minibatch and run one AdamW update."""
        acc = {k: np.zeros_like(v) for k, v in self.params.items()}
        total_loss = 0.0
        used = 0
        for sample in batch:
            loss, grads = self.compute_sample_gradients(sample)
            if grads is None:
                continue
            total_loss += loss
            used += 1
            for k, g in grads.items():
                acc[k] += g
        if used == 0:
            return 0.0

        inv_n = 1.0 / used
        sq_norm = 0.0
        for k in acc:
            acc[k] *= inv_n
            sq_norm += float(np.sum(acc[k] * acc[k]))
        norm = float(np.sqrt(sq_norm))
        scale = min(1.0, grad_clip / max(norm, 1e-8))

        self.step_count += 1
        t = self.step_count
        b1, b2, eps = 0.9, 0.999, 1e-8
        corr1 = 1.0 - b1 ** t
        corr2 = 1.0 - b2 ** t
        for k, param in self.params.items():
            g = acc[k] * scale
            m = self.adam_m[k] = b1 * self.adam_m[k] + (1.0 - b1) * g
            v = self.adam_v[k] = b2 * self.adam_v[k] + (1.0 - b2) * (g * g)
            m_hat = m / corr1
            v_hat = v / corr2
            if k.startswith("W_"):
                param *= (1.0 - lr * weight_decay)
            param -= lr * m_hat / (np.sqrt(v_hat) + eps)

        return total_loss / used

    def save(self, path=DEFAULT_WEIGHTS_PATH, metadata=None):
        path = Path(path)
        if metadata is not None:
            self.metadata.update(metadata)
        payload = {k: v for k, v in self.params.items()}
        payload["__hidden_dim__"] = np.array([self.hidden_dim], dtype=np.int32)
        payload["__global_dim__"] = np.array([GLOBAL_DIM], dtype=np.int32)
        payload["__cand_dim__"] = np.array([CAND_DIM], dtype=np.int32)
        payload["__metadata__"] = np.array([json.dumps(self.metadata, ensure_ascii=False)])
        path.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp_name = tempfile.mkstemp(prefix=".weights-", suffix=".npz", dir=str(path.parent))
        try:
            with os.fdopen(fd, "wb") as handle:
                np.savez_compressed(handle, **payload)
            os.replace(tmp_name, path)
        except BaseException:
            try:
                os.unlink(tmp_name)
            except OSError:
                pass
            raise

    @classmethod
    def load(cls, path=DEFAULT_WEIGHTS_PATH):
        path = Path(path)
        if not path.exists():
            return None
        with np.load(path, allow_pickle=False) as data:
            hidden_dim = int(data["__hidden_dim__"][0]) if "__hidden_dim__" in data else HIDDEN_DIM
            global_dim = int(data["__global_dim__"][0]) if "__global_dim__" in data else 24
            cand_dim = int(data["__cand_dim__"][0]) if "__cand_dim__" in data else 30
            if global_dim != GLOBAL_DIM or cand_dim != CAND_DIM or hidden_dim != HIDDEN_DIM:
                return None
            net = cls(hidden_dim=hidden_dim)
            for k, expected in net.params.items():
                if k not in data or data[k].shape != expected.shape:
                    return None
                net.params[k] = data[k].astype(np.float32)
            if "__metadata__" in data:
                try:
                    net.metadata = json.loads(str(data["__metadata__"][0]))
                except (ValueError, TypeError):
                    pass
        return net
