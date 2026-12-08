"""Universal multi-archetype 3D tile-matching simulator with partial observability."""
from collections import Counter
from random import Random


ARCHETYPES = ("pyramid_blind", "pillars_bridge", "crisscross_dense", "asymmetric_chaos", "wechat_real_mirror")
DIFFICULTIES = ("easy", "medium", "hard")

_DIFFICULTY_CFG = {
    "easy": {"min_tiles": 36, "max_tiles": 54, "min_kinds": 6, "max_kinds": 9, "cap": 5},
    "medium": {"min_tiles": 57, "max_tiles": 90, "min_kinds": 10, "max_kinds": 15, "cap": 6},
    "hard": {"min_tiles": 90, "max_tiles": 144, "min_kinds": 13, "max_kinds": 18, "cap": 6},
}

_TILE_HALF_W = 27
_TILE_HALF_H = 28


def _rects_overlap(ax, ay, bx, by, tol_x=50, tol_y=52):
    return abs(ax - bx) < tol_x and abs(ay - by) < tol_y


def _exposed_fraction(nx, ny, blockers):
    """Approximate exposed fraction on a 6x6 sample grid inside a tile face."""
    if not blockers:
        return 1.0
    exposed = 0
    for gy in (-20, -12, -4, 4, 12, 20):
        py = ny + gy
        for gx in (-20, -12, -4, 4, 12, 20):
            px = nx + gx
            blocked = False
            for bx, by in blockers:
                if abs(px - bx) < _TILE_HALF_W and abs(py - by) < _TILE_HALF_H:
                    blocked = True
                    break
            if not blocked:
                exposed += 1
    return exposed / 36.0


def _build_pyramid_blind(rng, target_tiles):
    """Overlapping central 3D pyramids/towers + 2-4 horizontal/vertical blind piles."""
    n_piles = rng.choice((2, 2, 3, 4))
    pile_sizes = [rng.randint(5, min(12, max(6, target_tiles // 6))) for _ in range(n_piles)]
    while sum(pile_sizes) > target_tiles - 18 and max(pile_sizes) > 4:
        idx = pile_sizes.index(max(pile_sizes))
        pile_sizes[idx] -= 1
    central_budget = target_tiles - sum(pile_sizes)

    # Central layers: staggered 3D pyramid (layer 0 = bottom-most, higher z = on top).
    # Coordinates inside canonical 490..900 x 210..620 board area.
    nodes = []
    placed = []
    layer_z = 0
    cols = rng.choice((4, 5))
    rows = rng.choice((4, 5))
    while len(placed) < central_budget and layer_z < 10:
        ox = 545 + (layer_z % 2) * 29
        oy = 240 + (layer_z % 2) * 29
        candidates = []
        margin = 1 if layer_z >= 4 and cols >= 5 else 0
        for r in range(margin, rows - margin):
            for c in range(margin, cols - margin):
                if layer_z == 0 or rng.random() < 0.80:
                    candidates.append((ox + c * 58, oy + r * 58, layer_z))
        rng.shuffle(candidates)
        for x, y, z in candidates:
            if len(placed) >= central_budget:
                break
            if any(abs(x - px) < 20 and abs(y - py) < 20 and pz == z for px, py, pz in placed):
                continue
            placed.append((x, y, z))
        layer_z += 1

    # Top up if needed on upper overlapping layers.
    while len(placed) < central_budget:
        x = 545 + rng.randint(0, 8) * 29
        y = 240 + rng.randint(0, 8) * 29
        z = max((pz for px, py, pz in placed if abs(px - x) < 48 and abs(py - y) < 48), default=-1) + 1
        placed.append((x, y, z))

    for x, y, z in placed:
        nodes.append({"x": int(x), "y": int(y), "z": int(z), "blind_group": -1, "blind_rank": 0})

    # Add 2-4 blind piles at bottom/sides (direction left, right, up).
    pile_specs = [
        (597, 677, -7, 0, "left"),
        (801, 677, 7, 0, "right"),
        (495, 420, 0, -7, "up"),
        (885, 420, 0, -7, "up"),
    ]
    for p_idx, size in enumerate(pile_sizes):
        bx, by, dx, dy, direction = pile_specs[p_idx % len(pile_specs)]
        # Stack bottom (depth 0) up to top exposed card (depth size - 1).
        for step in range(size):
            # Top card has highest z and rank 0; deeper cards are shifted outward by 7px.
            dist_from_top = size - 1 - step
            nx = bx + dx * dist_from_top
            ny = by + dy * dist_from_top
            nodes.append({
                "x": int(nx),
                "y": int(ny),
                "z": 100 + step,
                "blind_group": p_idx,
                "blind_rank": dist_from_top,
                "blind_dir": direction,
            })
    return nodes


def _build_pillars_bridge(rng, target_tiles):
    """6-10 tall interleaved columns (up to 12 deep, ~29px vertical steps) + bridge cards."""
    min_cols = max(6, min(10, (target_tiles - 14 + 11) // 12))
    n_cols = rng.randint(min_cols, 10)
    col_cap = n_cols * 12
    bridge_count = max(4, min(14, target_tiles // 8), target_tiles - col_cap)
    col_budget = target_tiles - bridge_count
    col_xs = [505 + round(i * (385 / max(1, n_cols - 1))) for i in range(n_cols)]
    depths = [min(12, col_budget // n_cols)] * n_cols
    rem_c = col_budget - sum(depths)
    for i in range(n_cols):
        if rem_c <= 0:
            break
        take = min(rem_c, 12 - depths[i])
        depths[i] += take
        rem_c -= take
    # Skew some columns deeper (up to 12 cards) while keeping all layers distinct vertically.
    if target_tiles >= 84 and n_cols >= 6:
        for _ in range(n_cols // 2):
            hi_c = rng.randrange(n_cols)
            lo_c = rng.randrange(n_cols)
            if hi_c != lo_c and depths[hi_c] < 12 and depths[lo_c] > 4:
                depths[hi_c] += 1
                depths[lo_c] -= 1
    rng.shuffle(depths)

    nodes = []
    step_y = 24 if max(depths) >= 11 else rng.choice((24, 29, 29))
    base_y = 515
    top_cards = []
    for c_idx, (cx, depth) in enumerate(zip(col_xs, depths)):
        # Bottom-most card is highest on screen (smallest y), top-most is lowest (largest y).
        for layer in range(depth):
            dist_from_top = depth - 1 - layer
            nx = cx + (rng.randint(-2, 2) if rng.random() < 0.25 else 0)
            ny = base_y - dist_from_top * step_y
            node = {"x": int(nx), "y": int(ny), "z": layer, "blind_group": -1, "blind_rank": 0}
            nodes.append(node)
            if layer == depth - 1:
                top_cards.append((nx, ny, layer))

    # Add bridge cards spanning pairs of columns or lower row.
    for b_idx in range(bridge_count):
        if top_cards and b_idx < len(top_cards) - 1 and rng.random() < 0.65:
            ax, ay, az = top_cards[b_idx]
            bx, by, bz = top_cards[b_idx + 1]
            nx = (ax + bx) // 2
            ny = (ay + by) // 2 + 18
            nz = max(az, bz) + 2
        else:
            nx = 540 + (b_idx * 58) % 340
            ny = 612 + (b_idx // 6) * 32
            nz = 15 + b_idx
        nodes.append({"x": int(nx), "y": int(ny), "z": int(nz), "blind_group": -1, "blind_rank": 0})
    return nodes


def _build_crisscross_dense(rng, target_tiles):
    """Dense staggered lattice with multi-blocker half-tile overlaps."""
    nodes = []
    grid_pts = []
    for gy in range(11):
        for gx in range(11):
            # Checkerboard half-step lattice ensures heavy multi-blocker dependencies.
            grid_pts.append((520 + gx * 33, 235 + gy * 34, (gx + gy) % 2))
    z = 0
    while len(nodes) < target_tiles and z < 10:
        parity = z % 2
        layer_pts = [(x, y) for x, y, p in grid_pts if p == parity and rng.random() < 0.72]
        rng.shuffle(layer_pts)
        for x, y in layer_pts:
            if len(nodes) >= target_tiles:
                break
            if any(abs(x - n["x"]) < 36 and abs(y - n["y"]) < 36 and n["z"] == z for n in nodes):
                continue
            nodes.append({"x": int(x), "y": int(y), "z": int(z), "blind_group": -1, "blind_rank": 0})
        z += 1
    while len(nodes) < target_tiles:
        x = 520 + rng.randint(0, 10) * 33
        y = 235 + rng.randint(0, 10) * 34
        top_z = max((n["z"] for n in nodes if _rects_overlap(x, y, n["x"], n["y"])), default=-1)
        nodes.append({"x": int(x), "y": int(y), "z": top_z + 1, "blind_group": -1, "blind_rank": 0})
    return nodes


def _build_asymmetric_chaos(rng, target_tiles):
    """Off-grid arbitrary 3D DAG clusters + side blind piles."""
    n_piles = rng.choice((1, 2))
    pile_sizes = [rng.randint(4, min(9, max(5, target_tiles // 8))) for _ in range(n_piles)]
    central_budget = target_tiles - sum(pile_sizes)

    nodes = []
    centers = [(rng.randint(530, 860), rng.randint(250, 560)) for _ in range(rng.randint(4, 6))]
    for idx in range(central_budget):
        cx, cy = centers[idx % len(centers)]
        nx = max(500, min(890, cx + rng.randint(-68, 68)))
        ny = max(220, min(610, cy + rng.randint(-64, 64)))
        top_z = max((n["z"] for n in nodes if _rects_overlap(nx, ny, n["x"], n["y"])), default=-1)
        nodes.append({"x": int(nx), "y": int(ny), "z": top_z + 1, "blind_group": -1, "blind_rank": 0})

    specs = [(555, 677, -7, 0, "left"), (845, 677, 7, 0, "right")]
    for p_idx, size in enumerate(pile_sizes):
        bx, by, dx, dy, direction = specs[p_idx % len(specs)]
        for step in range(size):
            dist = size - 1 - step
            nodes.append({
                "x": int(bx + dx * dist),
                "y": int(by + dy * dist),
                "z": 100 + step,
                "blind_group": p_idx,
                "blind_rank": dist,
                "blind_dir": direction,
            })
    return nodes


def _build_wechat_real_mirror(rng, target_tiles):
    """Mirror real WeChat Level 2: deep 29px vertical columns / staggered towers + blind piles + surface buffers."""
    use_deep_cols = rng.random() < 0.55
    if use_deep_cols:
        n_cols = rng.randint(7, 9) if target_tiles >= 90 else rng.randint(6, 8)
        reserve_count = rng.randint(3, 6)
        n_piles = rng.choice((1, 2)) if target_tiles >= 90 else rng.choice((0, 1, 2))
        pile_sizes = [rng.randint(6, 10) for _ in range(n_piles)] if n_piles else []
        while sum(pile_sizes) + reserve_count > target_tiles - n_cols * 4 and pile_sizes:
            if max(pile_sizes) > 4:
                idx = pile_sizes.index(max(pile_sizes))
                pile_sizes[idx] -= 1
            else:
                pile_sizes.pop()
        rem_central = target_tiles - sum(pile_sizes) - reserve_count
        col_budget = min(rem_central, n_cols * 12)
        extra_overlay = rem_central - col_budget
        depths = [min(12, col_budget // n_cols)] * n_cols
        rem_c = col_budget - sum(depths)
        for i in range(n_cols):
            if rem_c <= 0:
                break
            take = min(rem_c, 12 - depths[i])
            depths[i] += take
            rem_c -= take
        # Create realistic jagged bottom fronts (4..12 deep like last_frame / stall2_frame).
        for _ in range(n_cols):
            a = rng.randrange(n_cols)
            b = rng.randrange(n_cols)
            if a != b and depths[a] < 12 and depths[b] > 4:
                depths[a] += 1
                depths[b] -= 1
        col_xs = [515 + round(i * (365 / max(1, n_cols - 1))) for i in range(n_cols)]
        nodes = []
        step_y = 29
        top_y = 205
        for cx, depth in zip(col_xs, depths):
            for layer in range(depth):
                # Real vertical columns hang downward from top_y=205 (top card at lowest y = top_y + (depth-1)*29).
                ny = top_y + layer * step_y
                nodes.append({"x": int(cx), "y": int(ny), "z": layer, "blind_group": -1, "blind_rank": 0})
        for ex in range(extra_overlay):
            cx = col_xs[ex % n_cols]
            ny = 260 + ((ex // n_cols) * 62) % 240
            top_z = max((n["z"] for n in nodes if _rects_overlap(cx, ny, n["x"], n["y"])), default=-1)
            nodes.append({"x": int(cx + 22), "y": int(ny), "z": top_z + 1, "blind_group": -1, "blind_rank": 0})
        for r_idx in range(reserve_count):
            rx = 520 + r_idx * 62
            ry = 620
            nodes.append({"x": int(rx), "y": int(ry), "z": 0, "blind_group": -1, "blind_rank": 0})
        specs = [(597, 677, -7, 0, "left"), (801, 677, 7, 0, "right")]
        for p_idx, size in enumerate(pile_sizes):
            bx, by, dx, dy, direction = specs[p_idx % len(specs)]
            for step in range(size):
                dist = size - 1 - step
                nodes.append({
                    "x": int(bx + dx * dist),
                    "y": int(by + dy * dist),
                    "z": 100 + step,
                    "blind_group": p_idx,
                    "blind_rank": dist,
                    "blind_dir": direction,
                })
        return nodes

    n_piles = 2
    if target_tiles < 72:
        pile_sizes = [rng.randint(5, 8) for _ in range(n_piles)]
        reserve_count = rng.randint(3, 4)
    else:
        pile_sizes = [rng.randint(8, 12) for _ in range(n_piles)]
        reserve_count = rng.randint(4, 6)
    while sum(pile_sizes) + reserve_count > target_tiles - 24 and max(pile_sizes) > 5:
        idx = pile_sizes.index(max(pile_sizes))
        pile_sizes[idx] -= 1
    central_budget = target_tiles - sum(pile_sizes) - reserve_count

    nodes = []
    # Build staggered 29px-shifted central columns + diamond overlap so L1/L2/L3/L4 rims peek out cleanly.
    placed = []
    base_cols = [(553 + gx * 58, 239 + gy * 58) for gy in range(6) for gx in range(5)
                 if abs(gx - 2) + abs(gy - 2.5) <= 3.6]
    rng.shuffle(base_cols)
    # Place layered central waves with alternating 29px half-tile offsets per z layer.
    z = 0
    while len(placed) < central_budget and z < 12:
        sx = (z % 2) * 29
        sy = ((z // 2) % 2) * 29
        wave = list(base_cols)
        rng.shuffle(wave)
        for bx, by in wave:
            if len(placed) >= central_budget:
                break
            nx = min(874, max(505, bx + sx))
            ny = min(589, max(210, by + sy))
            if any(abs(nx - px) < 20 and abs(ny - py) < 20 and pz == z for px, py, pz in placed):
                continue
            top_z = max((pz for px, py, pz in placed if _rects_overlap(nx, ny, px, py)), default=-1)
            placed.append((nx, ny, top_z + 1))
        z += 1
    while len(placed) < central_budget:
        bx, by = rng.choice(base_cols)
        nx = min(874, max(505, bx + rng.choice((-29, 0, 29))))
        ny = min(589, max(210, by + rng.choice((-29, 0, 29))))
        top_z = max((pz for px, py, pz in placed if _rects_overlap(nx, ny, px, py)), default=-1)
        placed.append((nx, ny, top_z + 1))

    for x, y, z in placed:
        nodes.append({"x": int(x), "y": int(y), "z": int(z), "blind_group": -1, "blind_rank": 0})

    # Surface reserve-buffer leaves along lower apron (zero stack depth, non-blocking).
    for r_idx in range(reserve_count):
        rx = 520 + r_idx * 62
        ry = 618
        nodes.append({"x": int(rx), "y": int(ry), "z": 0, "blind_group": -1, "blind_rank": 0})

    # Two blind piles matching live-board / stop-board layout.
    specs = (
        [(597, 677, -7, 0, "left"), (801, 677, 7, 0, "right")]
        if rng.random() < 0.72
        else [(597, 677, -7, 0, "left"), (876, 336, 0, -7, "up")]
    )
    for p_idx, size in enumerate(pile_sizes):
        bx, by, dx, dy, direction = specs[p_idx % len(specs)]
        for step in range(size):
            dist = size - 1 - step
            nodes.append({
                "x": int(bx + dx * dist),
                "y": int(by + dy * dist),
                "z": 100 + step,
                "blind_group": p_idx,
                "blind_rank": dist,
                "blind_dir": direction,
            })
    return nodes


_ARCHETYPE_BUILDERS = {
    "pyramid_blind": _build_pyramid_blind,
    "pillars_bridge": _build_pillars_bridge,
    "crisscross_dense": _build_crisscross_dense,
    "asymmetric_chaos": _build_asymmetric_chaos,
    "wechat_real_mirror": _build_wechat_real_mirror,
}


def _link_dag_edges(nodes):
    """Compute blocking edges: higher-z overlapping tiles block lower-z tiles (and blind pile order)."""
    n = len(nodes)
    parents = [[] for _ in range(n)]
    children = [[] for _ in range(n)]
    for i in range(n):
        ni = nodes[i]
        for j in range(n):
            if i == j:
                continue
            nj = nodes[j]
            if nj["z"] <= ni["z"]:
                continue
            # Same blind pile: strict linear chain top -> ... -> bottom.
            if ni["blind_group"] >= 0 or nj["blind_group"] >= 0:
                if ni["blind_group"] == nj["blind_group"] and nj["z"] == ni["z"] + 1:
                    parents[i].append(j)
                    children[j].append(i)
                continue
            if _rects_overlap(ni["x"], ni["y"], nj["x"], nj["y"], tol_x=48, tol_y=50):
                parents[i].append(j)
                children[j].append(i)
    return parents, children


def _assign_kinds_constructively(rng, nodes, parents, children, n_kinds, max_cap, solvable=True):
    """Assign exact triple-balanced kinds; when solvable=True, guarantee >=1 valid peel solution."""
    n = len(nodes)
    assert n % 3 == 0, "total tiles must be a multiple of 3"
    n_triples = n // 3
    triple_kinds = [k % n_kinds for k in range(n_triples)]
    rng.shuffle(triple_kinds)

    if not solvable:
        deck = [k for k in triple_kinds for _ in range(3)]
        rng.shuffle(deck)
        return deck, None

    # Sample a valid top-down peel sequence where blind piles & deeper nodes are interleaved naturally.
    rem_parents = [len(p) for p in parents]
    frontier = [i for i in range(n) if rem_parents[i] == 0]
    order = []
    while frontier:
        # Mix random picks with occasional shallowest/deepest bias to create non-trivial multi-layer links.
        if rng.random() < 0.7:
            pick_idx = rng.randrange(len(frontier))
        else:
            pick_idx = max(range(len(frontier)), key=lambda idx: len(children[frontier[idx]]))
        u = frontier.pop(pick_idx)
        order.append(u)
        for v in children[u]:
            rem_parents[v] -= 1
            if rem_parents[v] == 0:
                frontier.append(v)

    assert len(order) == n, "DAG contains cycle"

    # Track exact remaining tile counts per kind (multiple of 3 initially).
    # Invariant: tray_cnt[k] + rem[k] == 0 (mod 3) always, and needed <= slots_left.
    rem = Counter()
    for k in triple_kinds:
        rem[k] += 3
    active = Counter()  # kind -> count currently in tray (1 or 2)
    kinds = [0] * n
    last_step_by_kind = {}

    for step, node_id in enumerate(order):
        slots_left = n - step
        slots_after = slots_left - 1
        occ = active.total()
        needed = sum(3 - cnt for cnt in active.values())

        can_complete = [k for k, cnt in active.items() if cnt == 2 and rem[k] > 0]
        can_pair = [k for k, cnt in active.items() if cnt == 1 and rem[k] > 0 and occ + 1 <= max_cap and (needed - 1) <= slots_after]
        has_pair = bool(can_complete)
        can_open = [
            k for k, cnt in rem.items()
            if cnt > 0 and active[k] == 0
            and occ + 1 <= max_cap
            and (needed + 2) <= slots_after
            and (has_pair or occ + 1 < max_cap)
        ]

        # Anti-clustering & adversarial buried parity: pick kinds furthest from their previous occurrence.
        def _spread_pick(choices):
            if len(choices) <= 1 or rng.random() < 0.28:
                return rng.choice(choices)
            ranked = sorted(choices, key=lambda k: (last_step_by_kind.get(k, -1000), rng.random()))
            return ranked[0] if rng.random() < 0.72 else ranked[min(1, len(ranked) - 1)]

        chosen = None
        if occ >= max_cap:
            chosen = _spread_pick(can_complete)
        elif needed >= slots_left:
            if can_complete and (not can_pair or rng.random() < 0.65):
                chosen = _spread_pick(can_complete)
            else:
                chosen = _spread_pick(can_pair)
        elif can_open and (occ <= 3 or (occ < max_cap - 1 and rng.random() < 0.62)):
            chosen = _spread_pick(can_open)
        elif can_pair and (occ < max_cap - 1 and rng.random() < 0.58):
            chosen = _spread_pick(can_pair)
        elif can_complete:
            chosen = _spread_pick(can_complete)
        elif can_pair:
            chosen = _spread_pick(can_pair)
        elif can_open:
            chosen = _spread_pick(can_open)
        else:
            chosen = can_complete[0] if can_complete else can_pair[0]

        kinds[node_id] = chosen
        last_step_by_kind[chosen] = step
        rem[chosen] -= 1
        active[chosen] += 1
        if active[chosen] == 3:
            del active[chosen]

    assert not active and sum(rem.values()) == 0, "constructive assignment failed invariant"
    return kinds, order


class TileMatchEnv:
    """Universal 3D tile-matching environment mirroring real game occlusion & blind piles."""

    def __init__(self, archetype=None, difficulty="medium", seed=0, solvable=True, hint_noise=True):
        self.archetype = archetype
        self.difficulty = difficulty
        self.base_seed = seed
        self.solvable = solvable
        self.hint_noise = hint_noise
        self.rng = Random(seed)

        self.nodes = []
        self.parents = []
        self.children = []
        self.kinds = []
        self.oracle_order = None
        self.removed = set()
        self.tray = Counter()
        self.steps = 0
        self.done = False
        self.won = False
        self.cleared_counts = Counter()
        self.seen_kinds = set()
        self._node_detect_rolls = {}
        self.active_archetype = "pyramid_blind"
        self.active_difficulty = difficulty
        self.n_kinds = 9
        self.reset(archetype=archetype, difficulty=difficulty, seed=seed, solvable=solvable)

    def reset(self, archetype=None, difficulty=None, seed=None, solvable=None):
        if seed is not None:
            self.rng = Random(seed)
        arch = archetype or self.archetype or self.rng.choice(ARCHETYPES)
        if arch == "all":
            arch = self.rng.choice(ARCHETYPES)
        diff = difficulty or self.difficulty or self.rng.choice(DIFFICULTIES)
        is_solvable = self.solvable if solvable is None else solvable
        cfg = _DIFFICULTY_CFG[diff]

        n_tiles = self.rng.randrange(cfg["min_tiles"], cfg["max_tiles"] + 1, 3)
        if arch == "wechat_real_mirror" and diff in ("medium", "hard"):
            low_t = 90 if diff == "hard" else 78
            high_t = 141 if diff == "hard" else 120
            n_tiles = self.rng.randrange(low_t, high_t, 3)
        n_kinds = self.rng.randint(cfg["min_kinds"], cfg["max_kinds"])
        nodes = _ARCHETYPE_BUILDERS[arch](self.rng, n_tiles)
        parents, children = _link_dag_edges(nodes)
        kinds, oracle_order = _assign_kinds_constructively(
            self.rng, nodes, parents, children, n_kinds, max_cap=cfg["cap"], solvable=is_solvable
        )

        self.active_archetype = arch
        self.active_difficulty = diff
        self.n_kinds = n_kinds
        self.nodes = nodes
        self.parents = parents
        self.children = children
        self.kinds = kinds
        self.oracle_order = oracle_order
        self.removed = set()
        self.tray = Counter()
        self.steps = 0
        self.done = False
        self.won = False
        self.cleared_counts = Counter()
        self.seen_kinds = set()
        self._node_detect_rolls = {i: self.rng.random() for i in range(len(nodes))}
        return self.observe()

    def _exposed_node_ids(self):
        return [
            i for i in range(len(self.nodes))
            if i not in self.removed and all(p in self.removed for p in self.parents[i])
        ]

    def _active_blind_counts(self):
        counts = Counter()
        for i, node in enumerate(self.nodes):
            if i not in self.removed and node["blind_group"] >= 0:
                counts[node["blind_group"]] += 1
        return counts

    def _descendant_count(self, node_id):
        seen = set()
        stack = [c for c in self.children[node_id] if c not in self.removed]
        while stack:
            cur = stack.pop()
            if cur in seen:
                continue
            seen.add(cur)
            for nxt in self.children[cur]:
                if nxt not in self.removed and nxt not in seen:
                    stack.append(nxt)
        return len(seen)

    def observe(self):
        """Return strictly partial-observability state matching vision.py's output schema."""
        exposed_ids = self._exposed_node_ids()
        exposed_set = set(exposed_ids)
        blind_group_counts = self._active_blind_counts()

        cards = []
        blind_piles = []
        node_to_card = {}
        for idx, nid in enumerate(exposed_ids):
            node = self.nodes[nid]
            kind = self.kinds[nid]
            self.seen_kinds.add(kind)
            node_to_card[nid] = idx

            bg = node["blind_group"]
            blind_len = max(0, blind_group_counts[bg] - 1) if bg >= 0 else 0
            desc = self._descendant_count(nid)
            has_child = desc > 0 or blind_len > 0

            if blind_len > 0:
                cover = round(min(1.0, 0.45 + 0.05 * blind_len), 3)
                stack_depth = round(0.45 * min(10, blind_len) + 0.35, 2)
                blind_piles.append({
                    "card_index": idx,
                    "x": node["x"],
                    "y": node["y"],
                    "direction": node.get("blind_dir", "left"),
                    "count": blind_len,
                })
            else:
                cover = round(min(1.0, 0.28 + 0.18 * min(4, desc)) if has_child else 0.05, 3)
                stack_depth = round(min(6.0, desc * 0.85), 2)

            cards.append({
                "x": node["x"],
                "y": node["y"],
                "kind": kind,
                "cover": cover,
                "stack_depth": stack_depth,
                "blind_pile_len": blind_len,
                "_node_id": nid,
            })

        # Compute unremoved DAG layers 1..12 ONLY for non-blind-interior nodes.
        depth_of = {nid: 0 for nid in exposed_ids}
        frontier = list(exposed_ids)
        for cur in frontier:
            cur_d = depth_of[cur]
            if cur_d >= 12:
                continue
            for ch in self.children[cur]:
                if ch in self.removed:
                    continue
                if ch not in depth_of:
                    active_p = [p for p in self.parents[ch] if p not in self.removed]
                    if all(p in depth_of for p in active_p):
                        next_d = max((depth_of[p] for p in active_p), default=0) + 1
                        if next_d <= 12:
                            depth_of[ch] = next_d
                            frontier.append(ch)

        # Build partial hints (L1..L12) respecting physical occlusion, unknown intermediate cards, & blind opacity.
        hints = []
        hint_index_by_nid = {}
        n_cards = len(cards)
        for target_layer in range(1, 13):
            layer_nodes = [
                nid for nid, d in depth_of.items()
                if d == target_layer and self.nodes[nid]["blind_group"] < 0
            ]
            for nid in layer_nodes:
                node = self.nodes[nid]
                active_p = [p for p in self.parents[nid] if p not in self.removed]
                if not active_p:
                    continue

                # Check geometric exposure vs ALL unremoved blocking tiles above this node.
                blockers_xy = [(self.nodes[p]["x"], self.nodes[p]["y"]) for p in active_p]
                exp_frac = _exposed_fraction(node["x"], node["y"], blockers_xy)
                min_exp = {1: 0.16, 2: 0.20, 3: 0.22}.get(target_layer, 0.24)
                if exp_frac < min_exp:
                    continue

                # Realistic detection recall by layer & exposed area (vertical columns stay visible at L5..L12!).
                if self.hint_noise:
                    base_recall = {1: 0.92, 2: 0.78, 3: 0.62, 4: 0.50}.get(target_layer, 0.44)
                    if exp_frac < 0.28:
                        base_recall *= 0.75
                    if self._node_detect_rolls.get(nid, 0.0) > base_recall:
                        continue

                # Resolve closest recognized lower blockers (bright cards or detected hints) & count unknown dark blockers.
                parent_nodes = []
                blocker_hints = []
                direct_bright = []
                unknown_dark = set()
                seen_walk = set()
                stack = list(active_p)
                while stack:
                    cur_p = stack.pop()
                    if cur_p in seen_walk:
                        continue
                    seen_walk.add(cur_p)
                    if cur_p in node_to_card:
                        ci = node_to_card[cur_p]
                        parent_nodes.append(ci)
                        direct_bright.append(ci)
                    elif cur_p in hint_index_by_nid:
                        hi = hint_index_by_nid[cur_p]
                        parent_nodes.append(n_cards + hi)
                        blocker_hints.append(hi)
                    else:
                        unknown_dark.add(cur_p)
                        for gp in self.parents[cur_p]:
                            if gp not in self.removed and gp not in seen_walk:
                                stack.append(gp)

                if not parent_nodes:
                    continue

                transitive_bright = set(direct_bright)
                for hi in blocker_hints:
                    transitive_bright.update(hints[hi]["blockers"])
                conf = round(
                    min(0.98, max(0.55, 0.55 + 0.55 * exp_frac - 0.04 * min(8, target_layer - 1))),
                    3,
                )
                hint = {
                    "x": node["x"],
                    "y": node["y"],
                    "kind": self.kinds[nid],
                    "blockers": sorted(transitive_bright),
                    "parent_nodes": sorted(set(parent_nodes)),
                    "layer": target_layer,
                    "unknown_blockers": len(unknown_dark),
                    "confidence": conf,
                    "fit": round(max(2.0, 12.0 - 10.0 * exp_frac + min(8, target_layer) * 0.9), 2),
                    "matching_pixels": round(min(1.0, 0.80 + 0.35 * exp_frac), 3),
                    "cover": 0.2,
                }
                if blocker_hints:
                    hint["blocker_hints"] = sorted(blocker_hints)
                hint_index_by_nid[nid] = len(hints)
                hints.append(hint)

        return {
            "cards": cards,
            "tray": self.tray.copy(),
            "hints": hints,
            "blind_piles": blind_piles,
            "memory_stats": {
                "seen_kinds": len(self.seen_kinds),
                "cleared_counts": dict(self.cleared_counts),
                "cleared_total": int(sum(self.cleared_counts.values())),
            },
        }

    def legal_card_indices(self, obs=None):
        cards = (obs or self.observe())["cards"]
        tray_total = self.tray.total()
        return [i for i, c in enumerate(cards) if (tray_total - 2 if self.tray[c["kind"]] == 2 else tray_total + 1) < 7]

    def step(self, card_index, obs=None):
        """Click the exposed card at `card_index` in `obs['cards']` (or current exposed list)."""
        if self.done:
            raise ValueError("episode already finished")
        if obs is not None and 0 <= card_index < len(obs["cards"]):
            nid = obs["cards"][card_index]["_node_id"]
        else:
            exposed = self._exposed_node_ids()
            nid = exposed[card_index]
        if nid in self.removed or any(p not in self.removed for p in self.parents[nid]):
            raise ValueError("selected card is not exposed")

        kind = self.kinds[nid]
        self.removed.add(nid)
        self.steps += 1
        prev_slots = self.tray.total()
        self.tray[kind] += 1
        cleared = False
        if self.tray[kind] == 3:
            del self.tray[kind]
            self.cleared_counts[kind] += 3
            cleared = True

        if self.tray.total() >= 7:
            self.done = True
            self.won = False
            reward = -1.0
        elif len(self.removed) == len(self.nodes) and self.tray.total() == 0:
            self.done = True
            self.won = True
            reward = 1.0
        else:
            # Dense shaping reward only used for optional TD diagnostics; RL uses real win outcome.
            reward = 0.04 if cleared else (0.01 if self.tray[kind] == 2 else -0.005)
            if not self.done and not self.legal_card_indices():
                self.done = True
                self.won = False
                reward = -1.0

        next_obs = None if self.done else self.observe()
        return next_obs, reward, self.done, {"won": self.won, "cleared": cleared, "slots": self.tray.total()}
