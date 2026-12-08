"""Counterexample for rollouts that solve sampled boards using unobserved labels."""
from collections import Counter, defaultdict
from functools import cache
from random import Random
import solver


def common_policy_scores(worlds, parents, initial_tray):
    size = len(parents)
    all_removed = (1 << size) - 1

    def observe(world_index, removed):
        kinds = worlds[world_index]
        return tuple((i, kinds[i]) for i, parents_mask in enumerate(parents)
                     if not (removed & (1 << i)) and not (parents_mask & ~removed))

    def apply(removed, distribution, tray, action):
        index, kind = action
        now = solver.add_card(Counter(dict(tray)), kind)
        if now.total() >= 7:
            return 0.0
        child = removed | (1 << index)
        updated_tray = tuple(sorted(now.items()))
        grouped = defaultdict(list)
        for world_index in distribution:
            grouped[observe(world_index, child)].append(world_index)
        return sum((len(world_ids) / len(distribution)) * evaluate(child, tuple(world_ids), updated_tray, observation)
                   for observation, world_ids in grouped.items())

    @cache
    def evaluate(removed, distribution, tray, observation):
        if removed == all_removed:
            return float(not tray)
        return max((apply(removed, distribution, tray, action) for action in observation), default=0.0)

    root = tuple(range(len(worlds)))
    observation = observe(0, 0)
    if any(observe(i, 0) != observation for i in root):
        raise ValueError("Root worlds need to share the same observation.")
    tray = tuple(sorted(initial_tray.items()))
    return {index: apply(0, root, tray, (index, kind)) for index, kind in observation}


if __name__ == "__main__":
    kinds = [(2, 3, 4, 0, 2, 1, 2, 3, 3, 4, 4),
             (2, 3, 4, 2, 0, 1, 2, 3, 3, 4, 4)]
    parents = (0, 0, 0, 2, 4, 6, 6, 6, 6, 6, 6)
    tray = Counter({0: 2, 1: 2})
    common = common_policy_scores(kinds, parents, tray)
    clairvoyant = {}
    for first in (0, 1, 2):
        solved = []
        for labels in kinds:
            world = [[label, 0.0, 0.0, parents[i], 0, i] for i, label in enumerate(labels)]
            score, _, _ = solver._simulate_world_from(world, tray, first, 14, None, None, Random(0))
            solved.append(score)
        clairvoyant[first] = sum(solved) / len(solved)
    print("Current exact rollout:", clairvoyant)
    print("Observation-conditioned exact values:", common)
    assert clairvoyant == {0: 1.0, 1: 1.0, 2: 1.0}
    assert common == {0: 0.5, 1: 1.0, 2: 1.0}
