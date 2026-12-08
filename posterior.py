"""Carry weighted blind-pile continuations across verified visual transitions."""
from collections import Counter
from math import hypot


def _chains(world, cards, hint_count):
    blind_chains = getattr(world, "blind_chains", None)
    if blind_chains is not None:
        return {str(cards[index]["track_id"]): sequence for index, sequence in blind_chains.items()
                if cards[index].get("track_id") is not None}

    first_hidden = len(cards) + hint_count
    children = {}
    for index in range(first_hidden, len(world)):
        mask = world[index][3]
        if mask > 0 and mask.bit_count() == 1:
            children.setdefault(mask.bit_length() - 1, []).append(index)
    chains = {}
    for index, card in enumerate(cards):
        track = card.get("track_id")
        length = int(card.get("blind_pile_len", 0))
        if track is None or length <= 0:
            continue
        sequence = []
        for _ in range(length):
            children_here = children.get(index, ())
            if len(children_here) != 1:
                break
            index = children_here[0]
            sequence.append(index)
        if sequence:
            chains[str(track)] = sequence
    return chains


def forecast(memory, theme, cards, hints, action_index, worlds):
    if memory is None or not worlds:
        return
    action = cards[action_index]
    particles = []
    for world in worlds:
        exposed = [node[0] for node in world if node[3] == (1 << action_index)]
        queues = {key: [world[index][0] for index in indexes]
                  for key, indexes in _chains(world, cards, len(hints)).items()}
        particles.append({"exposed": sorted(exposed), "queues": queues})
    memory["flip_prediction"] = {
        "theme": theme, "point": [action["x"], action["y"]],
        "track": action.get("track_id"), "particles": particles,
    }


def update(memory, theme, point, revealed, active_tracks):
    prediction = memory.pop("flip_prediction", None)
    if (not prediction or prediction["theme"] != theme or list(point) != prediction["point"]
            or revealed is None):
        return {}
    expected = Counter(card["kind"] for card in revealed)
    kept = []
    weights = []
    discarded = []
    active = {str(track) for track in active_tracks}
    source = str(prediction["track"])
    nearby = [card for card in revealed if hypot(card["x"] - point[0], card["y"] - point[1]) <= 28]
    successor = nearby[0] if len(nearby) == 1 else None
    for particle in prediction["particles"]:
        queues = particle["queues"]
        carried = {track: labels for track, labels in queues.items() if track in active and track != source}
        source_queue = queues.get(source, ())
        if successor is not None and source_queue:
            if successor["kind"] != source_queue[0]:
                discarded.append(carried)
                continue
            if len(source_queue) >= 2:
                carried[str(successor["track_id"])] = source_queue[1:]
        modeled = Counter(particle["exposed"])
        missing = (modeled - expected).total()
        unexpected = (expected - modeled).total()
        # A tray transition verifies the click. It does not fully verify the inferred occlusion graph.
        weights.append(0.30 ** missing * 0.15 ** unexpected)
        kept.append(carried)
    rebuilt_pile = not kept and bool(discarded)
    if rebuilt_pile:
        kept = discarded
        weights = [1.0] * len(kept)
    stats = {"revealed": len(revealed), "retained": len(kept),
             "rejected": 0 if rebuilt_pile else len(discarded),
             "rebuilt_pile": rebuilt_pile,
             "downweighted": sum(weight < 1.0 for weight in weights)}
    memory["posterior"] = {"theme": theme, "particles": kept, "weights": weights, "update": stats}
    return stats


def condition_world(world, cards, hint_count, queues):
    """Reuse supported blind-pile labels without changing tile totals or known labels."""
    first_hidden = len(cards) + hint_count
    chains = _chains(world, cards, hint_count)
    targets = [(index, kind) for track, sequence in chains.items()
               for index, kind in zip(sequence, queues.get(track, ()))]
    locked = set()
    for index, kind in targets:
        if world[index][0] == kind:
            locked.add(index)
            continue
        match = next((other for other in range(first_hidden, len(world))
                      if other not in locked and world[other][0] == kind), None)
        if match is not None:
            world[index][0], world[match][0] = world[match][0], world[index][0]
            locked.add(index)
