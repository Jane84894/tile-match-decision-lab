"""Observe only the pixels visible in the WeChat game window."""
import base64
from collections import Counter
from dataclasses import dataclass
from hashlib import blake2b
import json
import os
from pathlib import Path
import sys
import tempfile

import cv2
import numpy as np

import atlas
import long_search
import posterior
import tracking

from solver import (
    add_card,
    belief_search,
    build_dag,
    choose_move,
    choose_recovery_move,
    get_model,
    model_info,
    plan_chains,
    rollout,
    simulation_scores,
    unlock_paths,
)

WIDTH, HEIGHT = 983, 1054
CANVAS = (414, 44, 983, 1054)
CANVAS_W = CANVAS[2] - CANVAS[0]
CANVAS_H = CANVAS[3] - CANVAS[1]
BOARD = (465, 168, 930, 728)
TRAY = (437, 815, 960, 900)


@dataclass(frozen=True)
class Layout:
    ox: float = 0.0
    oy: float = 0.0
    sx: float = 1.0
    sy: float = 1.0
    width: int = WIDTH
    height: int = HEIGHT

    @property
    def is_identity(self):
        return self.ox == 0.0 and self.oy == 0.0 and self.sx == 1.0 and self.sy == 1.0

    def to_frame(self, x, y):
        if self.is_identity:
            return int(x), int(y)
        fx = int(round(self.ox + x * self.sx))
        fy = int(round(self.oy + y * self.sy))
        return max(0, min(self.width - 1, fx)), max(0, min(self.height - 1, fy))

    def to_canonical(self, x, y):
        if self.is_identity:
            return float(x), float(y)
        return (x - self.ox) / self.sx, (y - self.oy) / self.sy


IDENTITY_LAYOUT = Layout()


def _detect_theme(frame):
    # Check both a canvas margin and the upper edge of the tray.
    bg = frame[190, 470].astype(int)
    edge = frame[820, 490].astype(int)
    if bg[1] > 225 and bg[1] > bg[0] + 45 and edge[2] > edge[0] + 40:
        return "green"
    if bg[0] > 235 and bg[0] > bg[2] + 25 and bg[1] > bg[2] + 8 and edge[0] > edge[2] + 30:
        return "blue"
    return None


def _widest_true_run(flags):
    best = None
    start = None
    for index, active in enumerate(flags):
        if active and start is None:
            start = index
        elif not active and start is not None:
            if best is None or (index - start) > (best[1] - best[0]):
                best = (start, index)
            start = None
    if start is not None and (best is None or (len(flags) - start) > (best[1] - best[0])):
        best = (start, len(flags))
    return best


def _detect_canvas(frame):
    height, width = frame.shape[:2]
    blue, green, red = cv2.split(frame)
    bi, gi, ri = blue.astype(np.int16), green.astype(np.int16), red.astype(np.int16)
    green_bg = (green > 225) & (gi > bi + 45) & (ri < gi - 20)
    blue_bg = (blue > 235) & (bi > ri + 25) & (gi > ri + 8)
    mask = green_bg if int(green_bg.sum()) >= int(blue_bg.sum()) else blue_bg
    if float(mask.mean()) < 0.08:
        return None
    col_frac = mask.mean(axis=0)
    span = _widest_true_run(col_frac > 0.15)
    if span is None or (span[1] - span[0]) < max(200, int(width * 0.35)):
        return None
    x0, x1 = span
    row_frac = mask[:, x0:x1].mean(axis=1)
    ys = np.where(row_frac > 0.08)[0]
    if len(ys) == 0:
        return None
    y0, y1 = int(ys[0]), int(ys[-1]) + 1
    cw, ch = x1 - x0, y1 - y0
    if cw < 220 or ch < 380 or not (0.42 <= cw / ch <= 0.72):
        return None
    return x0, y0, x1, y1


def normalize_frame(frame):
    if frame is None or getattr(frame, "ndim", 0) != 3:
        raise ValueError("微信截图尺寸与当前已校准的布局不一致")
    height, width = frame.shape[:2]
    if height < 380 or width < 220:
        raise ValueError("微信截图尺寸与当前已校准的布局不一致")
    if (height, width) == (HEIGHT, WIDTH) and _detect_theme(frame) is not None:
        return frame, IDENTITY_LAYOUT
    rect = _detect_canvas(frame)
    if rect is None:
        if (height, width) == (HEIGHT, WIDTH):
            return frame, IDENTITY_LAYOUT
        raise ValueError("微信截图尺寸与当前已校准的布局不一致")
    x0, y0, x1, y1 = rect
    cw, ch = x1 - x0, y1 - y0
    # Prefer full-frame uniform resize when the capture matches the canonical WeChat window aspect ratio.
    expected_x0 = CANVAS[0] * (width / WIDTH)
    expected_y0 = CANVAS[1] * (height / HEIGHT)
    tol_x = max(3.0, width * 0.008)
    tol_y = max(3.0, height * 0.008)
    if (abs((width / height) - (WIDTH / HEIGHT)) < 0.015
            and abs(x0 - expected_x0) <= tol_x
            and abs(y0 - expected_y0) <= tol_y
            and abs(x1 - width) <= tol_x
            and abs(y1 - height) <= tol_y):
        interp = cv2.INTER_AREA if width >= WIDTH else cv2.INTER_CUBIC
        canonical = cv2.resize(frame, (WIDTH, HEIGHT), interpolation=interp)
        return canonical, Layout(0.0, 0.0, width / WIDTH, height / HEIGHT, width, height)
    interp = cv2.INTER_AREA if cw >= CANVAS_W else cv2.INTER_CUBIC
    crop = cv2.resize(frame[y0:y1, x0:x1], (CANVAS_W, CANVAS_H), interpolation=interp)
    canonical = np.zeros((HEIGHT, WIDTH, 3), dtype=np.uint8)
    canonical[CANVAS[1]:CANVAS[3], CANVAS[0]:CANVAS[2]] = crop
    sx = cw / CANVAS_W
    sy = ch / CANVAS_H
    ox = x0 - CANVAS[0] * sx
    oy = y0 - CANVAS[1] * sy
    return canonical, Layout(ox, oy, sx, sy, width, height)


def _encode_icon(icon):
    arr = np.clip(np.rint(icon), 0, 255).astype(np.uint8)
    return base64.b64encode(arr.tobytes()).decode("ascii")


def _decode_icon(encoded):
    raw = base64.b64decode(encoded.encode("ascii"))
    return np.frombuffer(raw, dtype=np.uint8).reshape((24, 24, 3)).astype(np.float32)


def load_memory(memory_path):
    if not memory_path:
        return {"version": 1, "banks": {}, "cleared": {}, "dark_priors": []}
    path = Path(memory_path)
    if not path.exists():
        return {"version": 1, "banks": {}, "cleared": {}, "dark_priors": []}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(data, dict) and isinstance(data.get("banks"), dict):
            data.setdefault("cleared", {})
            data.setdefault("dark_priors", [])
            return data
    except (OSError, ValueError):
        pass
    return {"version": 1, "banks": {}, "cleared": {}, "dark_priors": []}


def save_memory(memory_path, memory):
    if not memory_path:
        return
    path = Path(memory_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=".mem-", suffix=".tmp", dir=str(path.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            json.dump(memory, handle, ensure_ascii=False)
        os.replace(tmp_name, path)
    except OSError:
        try:
            os.unlink(tmp_name)
        except OSError:
            pass


def _memory_prototypes(memory, theme):
    if not memory or not theme:
        return []
    encoded = memory.get("banks", {}).get(theme, [])
    protos = []
    for item in encoded:
        try:
            protos.append(_decode_icon(item))
        except (ValueError, TypeError):
            continue
    return protos


def _update_memory_bank(memory, theme, prototypes, hints=None, cleared_kind=None):
    if not memory or not theme:
        return
    memory.setdefault("banks", {})[theme] = [_encode_icon(icon) for icon in prototypes]
    if cleared_kind is not None:
        cleared = memory.setdefault("cleared", {}).setdefault(theme, {})
        key = str(cleared_kind)
        cleared[key] = int(cleared.get(key, 0)) + 3
    if hints is not None:
        memory["dark_priors"] = [
            {
                "x": h["x"],
                "y": h["y"],
                "kind": h["kind"],
                "layer": h.get("layer", 1),
                "confidence": h.get("confidence", 0.85),
            }
            for h in hints[:32]
        ]


def _box_enclosed(x, y, w, h, bx, by, bw, bh, pad=4, center_dist=None):
    """Return True when a connected-component box sits inside an outer card box."""
    if bx - pad <= x and x + w <= bx + bw + pad and by - pad <= y and y + h <= by + bh + pad:
        return True
    cx, cy = x + w * 0.5, y + h * 0.5
    if center_dist is not None:
        ox, oy = bx + bw * 0.5, by + bh * 0.5
        if abs(cx - ox) < center_dist and abs(cy - oy) < center_dist:
            return True
    return w * h < bw * bh and bx <= cx <= bx + bw and by <= cy <= by + bh


def _components_boxes(frame, region, theme, tray=False):
    left, top, right, bottom = region
    section = frame[top:bottom, left:right]
    blue, green, red = cv2.split(section)
    if theme == "blue":
        difference = np.abs(green.astype(np.int16) - red)
        light = ((blue > 226) & (((red > 227) & (green > 217)) | ((red > 172) & (green < 219)))
                 & ~((green < 198) & (difference < 7) & (blue > 241)))
    else:
        difference = green.astype(np.int16) - blue
        light = ((red > 220) & (green > 225) & (blue > 150)
                 & (difference > 4) & (difference < 85))
    light = light.astype(np.uint8)
    _, _, stats, _ = cv2.connectedComponentsWithStats(light)
    if tray:
        boxes = []
        fragments = []
        for x, y, width, height, area in stats[1:]:
            if area < 450:
                continue
            if theme == "blue" and (width < 24 or width > 90):
                continue
            if 34 <= width <= 78 and 37 <= height <= 78:
                boxes.append([int(x), int(y), int(width), int(height)])
            else:
                fragments.append((int(x), int(y), int(width), int(height)))
        boxes.sort(key=lambda b: b[2] * b[3], reverse=True)
        kept_boxes = []
        for box in boxes:
            if any(_box_enclosed(box[0], box[1], box[2], box[3], kb[0], kb[1], kb[2], kb[3], pad=4) for kb in kept_boxes):
                continue
            kept_boxes.append(box)
        kept_boxes.sort(key=lambda b: b[0])
        for fx, fy, fw, fh in fragments:
            if any(_box_enclosed(fx, fy, fw, fh, kb[0], kb[1], kb[2], kb[3], pad=2) for kb in kept_boxes):
                continue
            merged = False
            if theme == "blue" and fh < 37:
                for box in kept_boxes:
                    bx, by, bw, bh = box
                    if bx - 4 <= fx and fx + fw <= bx + bw + 4 and fy >= by and fy + fh <= by + 78:
                        box[3] = max(bh, fy + fh - by)
                        merged = True
                        break
            if not merged:
                raise ValueError("卡槽图像不完整，可能正在播放动画")
        for x, y, width, height in kept_boxes:
            picture = section[y + 3:y + height - 4, x + 3:x + width - 3]
            yield int(left + x + width // 2), int(top + y + height // 2), picture
        return
    board_boxes = []
    for x, y, width, height, area in stats[1:]:
        if area < 450:
            continue
        raw_w, raw_h = int(width), int(height)
        if theme == "blue":
            if not (34 <= width <= 56 and 38 <= height <= 64):
                continue
            if width < 48 or height < 45:
                patch = light[y:y + 54, x:x + 54]
                if (patch.shape != (54, 54) or patch[:12, :12].mean() < 0.5
                        or patch[3:48, 45:53].mean() < 0.23):
                    continue
                width = 54
            height = 54
        elif not (48 <= width <= 56 and 50 <= height <= 57):
            continue
        board_boxes.append((int(x), int(y), int(width), int(height), raw_w, raw_h))
    board_boxes.sort(key=lambda b: b[4] * b[5], reverse=True)
    kept_board = []
    for box in board_boxes:
        x, y, width, height, raw_w, raw_h = box
        if any(
            _box_enclosed(x, y, raw_w, raw_h, kb[0], kb[1], kb[4], kb[5], pad=4, center_dist=24)
            or _box_enclosed(x, y, width, height, kb[0], kb[1], kb[2], kb[3], pad=4, center_dist=24)
            for kb in kept_board
        ):
            continue
        kept_board.append(box)
    for x, y, width, height, _, _ in kept_board:
        picture = section[y + 3:y + height - 4, x + 3:x + width - 3]
        yield int(left + x + width // 2), int(top + y + height // 2), picture


def components(frame, region, theme, tray=False):
    for cx, cy, picture in _components_boxes(frame, region, theme, tray=tray):
        icon = cv2.resize(picture, (24, 24), interpolation=cv2.INTER_AREA).astype(np.float32)
        yield cx, cy, icon


def components_highres(frame, region, theme, tray=False):
    for cx, cy, picture in _components_boxes(frame, region, theme, tray=tray):
        icon24 = cv2.resize(picture, (24, 24), interpolation=cv2.INTER_AREA).astype(np.float32)
        icon48 = cv2.resize(picture, (48, 48), interpolation=cv2.INTER_AREA).astype(np.float32)
        yield cx, cy, icon24, icon48


def distance(icon, prototype):
    return float(np.mean(np.abs(icon - prototype)))


def _dark_tile_fraction(patch):
    if patch.size == 0:
        return 0.0
    b, g, r = patch[:, :, 0], patch[:, :, 1], patch[:, :, 2]
    bi, gi, ri = b.astype(np.int16), g.astype(np.int16), r.astype(np.int16)
    is_canvas = ((g > 225) & (gi > bi + 45)) | ((b > 235) & (bi > ri + 25) & (gi > ri + 8))
    is_bright = (g > 215) & (r > 205) & (b > 145)
    is_dark = (~is_canvas) & (~is_bright) & (patch.max(axis=2) < 200) & (patch.min(axis=2) > 15)
    return float(is_dark.mean())


def _count_rim_stripes(strip, axis):
    """Count thin dark card-edge shadow stripes (e.g. horizontal blind piles or dense columns)."""
    if strip.size == 0:
        return 0
    b, g, r = strip[:, :, 0], strip[:, :, 1], strip[:, :, 2]
    bi, gi, ri = b.astype(np.int16), g.astype(np.int16), r.astype(np.int16)
    is_canvas = ((g > 225) & (gi > bi + 45)) | ((b > 235) & (bi > ri + 25) & (gi > ri + 8))
    non_canvas = (~is_canvas).mean(axis=axis)
    gray = strip.mean(axis=2).mean(axis=axis)
    stripes = 0
    last = -10
    for idx in range(1, len(gray) - 1):
        if non_canvas[idx] < 0.55:
            break
        if gray[idx] < 118 and gray[idx] <= gray[idx - 1] and gray[idx] <= gray[idx + 1] and idx - last >= 4:
            stripes += 1
            last = idx
    return stripes


def _scan_blind_strip(strip, axis):
    """Inspect outward strip for uniform tight card-rim stacks up to 160px."""
    if strip.size == 0 or strip.shape[1 - axis] < 12 or strip.shape[axis] < 7:
        return 0
    b, g, r = strip[:, :, 0], strip[:, :, 1], strip[:, :, 2]
    bi, gi, ri = b.astype(np.int16), g.astype(np.int16), r.astype(np.int16)
    is_canvas = ((g > 225) & (gi > bi + 45)) | ((b > 235) & (bi > ri + 25) & (gi > ri + 8))
    non_canvas = (~is_canvas).mean(axis=axis)
    end = 0
    limit = len(non_canvas)
    while end < limit and non_canvas[end] > 0.60:
        end += 1
    if end < 12:
        return 0
    sub = strip[:, :end] if axis == 0 else strip[:end, :]
    # Measure pixel variance across the perpendicular axis (rows for left/right, cols for up/down).
    perp_std = float(sub.astype(np.float32).std(axis=axis).mean())
    is_bright = float(((sub[:, :, 1] > 215) & (sub[:, :, 2] > 205) & (sub[:, :, 0] > 145)).mean())
    if perp_std > 10.5 or is_bright > 0.05:
        return 0
    gray = sub.mean(axis=2).mean(axis=axis)
    rims = [
        idx for idx in range(1, len(gray) - 1)
        if gray[idx] < 125 and gray[idx] <= gray[idx - 1] and gray[idx] <= gray[idx + 1]
    ]
    dedup = []
    for pos in rims:
        if not dedup:
            if pos > 15:
                return 0
            dedup.append(pos)
            continue
        gap = pos - dedup[-1]
        # A gap > 15px indicates a full tile face rather than an ~8px stacked blind-pile rim.
        if gap > 15:
            break
        if gap >= 4:
            dedup.append(pos)
    if len(dedup) < 2:
        return 0
    diffs = [dedup[i] - dedup[i - 1] for i in range(1, len(dedup))]
    med_pitch = float(np.median(diffs))
    if not (5.0 <= med_pitch <= 13.0):
        return 0
    eff_end = min(end, dedup[-1] + 4)
    return max(len(dedup), round(eff_end / max(7.3, med_pitch)))


def _blind_piles_for_canonical(canonical, coords):
    """Detect all active blind-pile stacks (up to 160px left/right/up/down) on canonical board."""
    h, w = canonical.shape[:2]
    x_min, y_min = CANVAS[0], CANVAS[1]
    piles = []
    per_card = [0] * len(coords)
    for idx, (x, y) in enumerate(coords):
        ix, iy = int(round(x)), int(round(y))
        scans = (
            ("left", canonical[max(0, iy - 18):min(h, iy + 18), max(x_min, ix - 188):max(x_min, ix - 28)][:, ::-1], 0),
            ("right", canonical[max(0, iy - 18):min(h, iy + 18), min(w, ix + 28):min(w, ix + 188)], 0),
            ("up", canonical[max(y_min, iy - 188):max(y_min, iy - 28), max(x_min, ix - 18):min(w, ix + 18)][::-1, :], 1),
            ("down", canonical[min(h, iy + 33):min(h, iy + 193), max(x_min, ix - 18):min(w, ix + 18)], 1),
        )
        best_dir = None
        best_cnt = 0
        for direction, strip, axis in scans:
            cnt = _scan_blind_strip(strip, axis)
            if cnt > best_cnt:
                best_cnt = cnt
                best_dir = direction
        if best_cnt > 0:
            per_card[idx] = best_cnt
            piles.append({"card_index": idx, "x": ix, "y": iy, "direction": best_dir, "count": best_cnt})
    return piles, per_card


def detect_blind_piles(frame, cards):
    """Return blind_piles list with coordinates mapped to the input frame."""
    if not cards:
        return []
    canonical, layout = normalize_frame(frame)
    coords = [layout.to_canonical(c["x"], c["y"]) if not layout.is_identity else (c["x"], c["y"]) for c in cards]
    piles, _ = _blind_piles_for_canonical(canonical, coords)
    if layout.is_identity:
        return piles
    return [{**bp, "x": cards[bp["card_index"]]["x"], "y": cards[bp["card_index"]]["y"]} for bp in piles]


def estimate_stack_depth(canonical, x, y, blind_len=0):
    """Estimate structural stack depth beneath/around a bright card from 4-sided rims & blind piles."""
    h, w = canonical.shape[:2]
    top = _dark_tile_fraction(canonical[max(0, y - 38):max(0, y - 28), max(0, x - 22):min(w, x + 22)])
    bot = _dark_tile_fraction(canonical[min(h, y + 28):min(h, y + 38), max(0, x - 22):min(w, x + 22)])
    left = _dark_tile_fraction(canonical[max(0, y - 22):min(h, y + 22), max(0, x - 44):max(0, x - 28)])
    right = _dark_tile_fraction(canonical[max(0, y - 22):min(h, y + 22), min(w, x + 28):min(w, x + 44)])

    # Subtract baseline tile drop-shadow lip on bottom and thin side bevels so floating cards score ~0.
    rim_score = (
        max(0.0, top - 0.12)
        + max(0.0, bot - 0.72) * 1.2
        + max(0.0, left - 0.14)
        + max(0.0, right - 0.14)
    )
    if blind_len > 0:
        depth = rim_score + 0.45 * min(12, blind_len)
    else:
        left_ext = canonical[max(0, y - 16):min(h, y + 16), max(0, x - 76):max(0, x - 28)][:, ::-1]
        right_ext = canonical[max(0, y - 16):min(h, y + 16), min(w, x + 28):min(w, x + 76)]
        top_ext = canonical[max(0, y - 76):max(0, y - 28), max(0, x - 16):min(w, x + 16)][::-1, :]
        stripes = max(
            _count_rim_stripes(left_ext, axis=0),
            _count_rim_stripes(right_ext, axis=0),
            _count_rim_stripes(top_ext, axis=1),
        )
        depth = rim_score + 0.35 * min(6, stripes)
    return round(float(depth), 2)


def _annotate_card_depths(cards, hints):
    if not cards or not hints:
        return
    dag = build_dag(cards, hints)
    for idx, card in enumerate(cards):
        desc = dag["descendant_counts"][idx]
        if desc > 0:
            base = float(card.get("stack_depth", 0.0))
            card["stack_depth"] = round(max(base, base + 0.65 * desc), 2)


def read_board(frame, prototypes=()):
    canonical, layout = normalize_frame(frame)
    theme = _detect_theme(canonical)
    if theme is None:
        raise ValueError("当前画面未识别为本关的牌区和卡槽")
    groups = list(prototypes)
    match_limit = 26.0 if theme == "blue" else 22.0
    snap_limit = 30.0 if theme == "blue" else 27.5
    full_deck_size = 12 if theme == "blue" else 16

    def kind_of(icon):
        possible = sorted((distance(icon, other), i) for i, other in enumerate(groups))
        if possible and possible[0][0] < match_limit:
            if len(possible) > 1 and possible[1][0] - possible[0][0] < 2.0:
                raise ValueError("牌面图案存在歧义")
            return possible[0][1]
        if (possible and len(groups) >= full_deck_size
                and possible[0][0] < snap_limit
                and (len(possible) == 1 or possible[1][0] - possible[0][0] >= 4.0)):
            return possible[0][1]
        groups.append(icon)
        return len(groups) - 1

    cards = []
    canon_coords = []
    canon_h, canon_w = canonical.shape[:2]
    for x, y, icon in components(canonical, BOARD, theme):
        # Dark pixels just beyond a card edge indicate that another tile may be underneath.
        y0, y1 = max(0, y - 30), min(canon_h, y + 31)
        x0, x1 = max(0, x - 30), min(canon_w, x + 31)
        ring = canonical[y0:y1, x0:x1]
        edges = np.concatenate((ring[:, :2].reshape(-1, 3), ring[:, -2:].reshape(-1, 3)))
        cover_hint = float(np.mean((edges[:, 1] < 195) & (edges[:, 1] > 65)))
        fx, fy = layout.to_frame(x, y)
        canon_coords.append((x, y))
        cards.append({
            "x": fx,
            "y": fy,
            "kind": kind_of(icon),
            "cover": round(cover_hint, 3),
            "stack_depth": 0.0,
            "blind_pile_len": 0,
        })

    _, blind_counts = _blind_piles_for_canonical(canonical, canon_coords)
    for idx, (cx, cy) in enumerate(canon_coords):
        bl = blind_counts[idx]
        cards[idx]["blind_pile_len"] = bl
        cards[idx]["stack_depth"] = estimate_stack_depth(canonical, cx, cy, blind_len=bl)

    tray = Counter(kind_of(icon) for _, _, icon in components(canonical, TRAY, theme, tray=True))
    if tray.total() >= 7 or max(tray.values(), default=0) > 2:
        raise ValueError("卡槽未稳定或图案尚未匹配")
    return cards, tray, groups


def lattice_axis(values, origin, pitch, indices):
    expected = {}
    for value in values:
        grid_line = round((value - origin) / pitch)
        if abs((origin + grid_line * pitch) - value) <= 6:
            expected.setdefault(grid_line, []).append(value)
    if len(expected) >= 3:
        grid = np.array(sorted(expected))
        centers = [np.median(expected[index]) for index in grid]
        estimated_pitch, estimated_origin = np.polyfit(grid, centers, 1)
        if abs(estimated_pitch - pitch) < 0.8:
            pitch, origin = estimated_pitch, estimated_origin
    elif expected:
        origin += float(np.median([np.median(samples) - (origin + index * pitch)
                                   for index, samples in expected.items()]))
    return [round(origin + index * pitch) for index in indices]


def _calibrated_confidence(error, support, margin, allowed_count, layer):
    fit_term = max(0.0, 1.0 - error / 22.0)
    margin_term = min(1.0, max(0.0, (margin - 5.0) / 18.0))
    area_term = min(1.0, allowed_count / 220.0)
    raw = 0.45 * fit_term + 0.30 * support + 0.15 * margin_term + 0.10 * area_term
    if layer >= 2:
        raw *= 0.94
        return round(float(min(0.96, max(0.55, raw))), 3)
    return round(float(min(0.99, max(0.58, raw))), 3)


def _seed_prototypes(memory, theme, use_atlas=False, atlas_path=None):
    """Build initial prototype list from session memory, optionally pre-seeded with the persistent atlas."""
    mem_protos = _memory_prototypes(memory, theme) if memory else []
    if not use_atlas or theme not in ("green", "blue"):
        return mem_protos, None
    atlas_data = atlas.load_atlas(atlas_path)
    theme_atlas = atlas_data.get(theme) or {}
    atlas_icons24 = theme_atlas.get("icons24", ())
    if not mem_protos:
        return [ic.copy() for ic in atlas_icons24], theme_atlas
    # Preserve existing session kind indices while appending any unseen global atlas icons
    # so cold-start dark tiles can be matched without shifting session IDs.
    merged = list(mem_protos)
    match_limit = 23.0 if theme == "blue" else 22.0
    for ic in atlas_icons24:
        if all(distance(ic, existing) >= match_limit for existing in merged):
            merged.append(ic.copy())
    return merged, theme_atlas


def _bright_face_mask(canonical, theme):
    blue, green, red = cv2.split(canonical)
    if theme == "blue":
        difference = np.abs(green.astype(np.int16) - red)
        return ((blue > 226) & (((red > 227) & (green > 217)) | ((red > 172) & (green < 219)))
                & ~((green < 198) & (difference < 7) & (blue > 241)))
    difference = green.astype(np.int16) - blue
    return ((red > 220) & (green > 225) & (blue > 150) & (difference > 4) & (difference < 85))


def hidden_hints(frame, cards, prototypes, *, theme_atlas=None, occlusion_overrides=None):
    if not cards or not prototypes:
        return []
    canonical, layout = normalize_frame(frame)
    theme = _detect_theme(canonical)
    bright_mask = _bright_face_mask(canonical, theme) if theme else None
    if layout.is_identity:
        canon_cards = cards
    else:
        canon_cards = []
        for card in cards:
            cx, cy = layout.to_canonical(card["x"], card["y"])
            canon_cards.append({**card, "x": cx, "y": cy})
    canon_h, canon_w = canonical.shape[:2]
    central = [card for card in canon_cards if card["y"] < 645]
    xs = lattice_axis([card["x"] for card in central], 523.5, 29.2, range(13))
    ys = lattice_axis([card["y"] for card in central], 238, 29.27, range(-2, 16))
    col_pitch_y = 29.27
    if len(ys) >= 2:
        diffs_y = [ys[i] - ys[i - 1] for i in range(1, len(ys))]
        med_y = float(np.median(diffs_y))
        if 26.0 <= med_y <= 32.0:
            col_pitch_y = med_y
    offsets = np.arange(-23, 25, 2)
    offsets_x = offsets[None, :]
    offsets_y = offsets[:, None]
    proto_stack = np.stack(prototypes, axis=0).astype(np.float32)
    _, grad_stack48 = atlas.build_highres_bank(prototypes, theme_atlas) if theme_atlas else (None, None)
    symbol_stack = (np.ptp(proto_stack, axis=3) > 62) | (proto_stack.max(axis=3) < 185)
    tints_l1 = np.array((0.57, 0.61, 0.65), dtype=np.float32).reshape(1, 3, 1, 1, 1)
    tinted_l1 = proto_stack[:, None, :, :, :] * tints_l1
    tints_l2 = np.array((0.46, 0.52, 0.57, 0.61, 0.65), dtype=np.float32).reshape(1, 5, 1, 1, 1)
    tinted_l2 = proto_stack[:, None, :, :, :] * tints_l2
    tints_l3 = np.array((0.40, 0.46, 0.52, 0.57, 0.61), dtype=np.float32).reshape(1, 5, 1, 1, 1)
    tinted_l3 = proto_stack[:, None, :, :, :] * tints_l3
    tints_l4 = np.array((0.36, 0.42, 0.47, 0.52, 0.58), dtype=np.float32).reshape(1, 5, 1, 1, 1)
    tinted_l4 = proto_stack[:, None, :, :, :] * tints_l4

    def _edge_intrudes(hx, hy, tx, ty):
        if bright_mask is None:
            return False
        x0 = max(0, int(round(max(hx - 27, tx - 28))))
        x1 = min(canon_w, int(round(min(hx + 28, tx + 29))))
        y0 = max(0, int(round(max(hy - 29, ty - 30))))
        y1 = min(canon_h, int(round(min(hy + 30, ty + 31))))
        if x1 <= x0 or y1 <= y0:
            return False
        return int(bright_mask[y0:y1, x0:x1].sum()) >= 12

    def measure_patch(x, y, occluders, tinted_stack, layer, column_scan=False):
        if x - 24 < 0 or y - 24 < 0 or x + 24 > canon_w or y + 24 > canon_h:
            return None, 999.0
        ex = x + offsets_x
        ey = y + offsets_y
        allowed = np.ones((24, 24), dtype=bool)
        hit_occluders = []
        for tag, index, tile in occluders:
            dx = abs(x - tile["x"])
            dy = abs(y - tile["y"])
            if dx > 54.0 or dy > 58.0:
                continue
            overlap = (np.abs(ex - tile["x"]) < 29) & (np.abs(ey - tile["y"]) < 31)
            ox = max(0.0, 56.0 - dx)
            oy = max(0.0, 60.0 - dy)
            is_hit = int(overlap.sum()) >= 4 or (ox >= 5.5 and oy >= 5.5)
            if not is_hit and tag == "card" and ox >= 2.0 and oy >= 2.0:
                is_hit = _edge_intrudes(x, y, tile["x"], tile["y"])
            if is_hit:
                hit_occluders.append((tag, index))
                allowed &= ~overlap
        allowed_count = int(allowed.sum())
        min_allowed = 52 if layer == 1 else 72
        if not hit_occluders or allowed_count < min_allowed:
            return None, 999.0
        if not column_scan:
            if layer == 2 and not any(tag == "hint" for tag, _ in hit_occluders):
                return None, 999.0
            if layer == 3 and not any(tag == "hint2" for tag, _ in hit_occluders):
                return None, 999.0
            if layer == 4 and not any(tag == "hint3" for tag, _ in hit_occluders):
                return None, 999.0
        raw48 = canonical[y - 24:y + 24, x - 24:x + 24]
        patch = cv2.resize(raw48, (24, 24), interpolation=cv2.INTER_AREA).astype(np.float32)
        patch_a = patch[allowed]
        if allowed_count < 105 and float(patch_a.mean()) >= 210:
            return None, 999.0
        if allowed_count < 72 and float(patch_a.std()) < 14.0:
            return None, 999.0
        if layer >= 3 and float(patch_a.std()) < 10.0:
            return None, 999.0

        # Symmetric Ink Consistency: observed dark-tile ink pixels must also be inked in candidate prototype.
        est_tint = min(0.68, max(0.35, float(np.percentile(patch_a.max(axis=-1), 85)) / 245.0))
        ptp_thresh = max(24.0, min(42.0, 62.0 * est_tint * 0.95))
        dark_thresh = max(72.0, min(120.0, 185.0 * est_tint * 0.92))
        patch_ink = (np.ptp(patch_a, axis=-1) > ptp_thresh) | (patch_a.max(axis=-1) < dark_thresh)
        patch_ink_count = int(patch_ink.sum())
        min_sym_ov = 0.60 if allowed_count < 160 else 0.52

        symbols_a = symbol_stack[:, allowed]
        intense_counts = symbols_a.sum(axis=1)
        min_intense = 18 if (layer == 1 and allowed_count < 72) else 24
        valid_kinds = []
        for kind in range(len(prototypes)):
            intense_count = int(intense_counts[kind])
            if intense_count < min_intense:
                continue
            if patch_ink_count >= 18:
                ink_ov = float((symbols_a[kind] & patch_ink).sum()) / patch_ink_count
                if ink_ov < min_sym_ov:
                    continue
            valid_kinds.append((kind, intense_count))
        if not valid_kinds:
            return None, 999.0

        deltas = np.abs(tinted_stack[:, :, allowed] - patch_a).mean(axis=-1)
        allowed_means = deltas.mean(axis=2)
        candidates = []
        for kind, intense_count in valid_kinds:
            d_int = deltas[kind][:, symbols_a[kind]]
            if patch_ink_count >= 18:
                d_pi = deltas[kind][:, patch_ink]
                errors = (allowed_means[kind] + d_int.mean(axis=1) + d_pi.mean(axis=1)) / 3.0
            else:
                errors = (allowed_means[kind] + d_int.mean(axis=1)) * 0.5
            supports = (d_int < 22).mean(axis=1)
            best_t = int(np.argmin(errors))
            candidates.append((float(errors[best_t]), -float(supports[best_t]), intense_count, kind))
        if not candidates:
            return None, 999.0
        candidates.sort()
        error, negative_support, intense_count, kind = candidates[0]
        if layer == 1:
            if allowed_count >= 105 and intense_count >= 40:
                max_error, min_support, min_margin = 13.0, 0.82, 7.0
            elif allowed_count >= 72 and intense_count >= 24:
                max_error, min_support, min_margin = 10.5, 0.88, 9.0
            else:
                # Tight 11..14px sliver gate: high precision + clear margin only.
                max_error, min_support, min_margin = 8.8, 0.92, 11.5
        elif layer == 2:
            if allowed_count >= 105 and intense_count >= 40:
                max_error, min_support, min_margin = 11.5, 0.85, 9.0
            else:
                max_error, min_support, min_margin = 9.5, 0.90, 11.0
        elif layer == 3:
            max_error, min_support, min_margin = 11.0, 0.86, 9.5
        elif column_scan:
            max_error, min_support, min_margin = (10.5, 0.88, 9.5) if allowed_count >= 105 else (9.0, 0.90, 11.0)
        else:
            max_error, min_support, min_margin = 9.0, 0.90, 11.0
        if error > max_error or -negative_support < min_support:
            return None, error
        competing = [row[0] for row in candidates[1:]]
        for other in range(len(prototypes)):
            if other != kind and int(intense_counts[other]) < min_intense:
                competing.append(float(allowed_means[other].min()))
        margin = (min(competing) - error) if competing else 20.0
        if margin < min_margin:
            return None, error
        support = -negative_support
        grad_sim = None
        if grad_stack48 is not None and kind < len(grad_stack48):
            allowed48 = np.repeat(np.repeat(allowed, 2, axis=0), 2, axis=1)
            obs_g = atlas.compute_grad48(raw48)[allowed48]
            ref_g = grad_stack48[kind][allowed48]
            denom = float(np.linalg.norm(obs_g) * np.linalg.norm(ref_g))
            if denom > 1e-3:
                grad_sim = float(np.dot(obs_g, ref_g) / denom)
                if grad_sim < 0.22 and allowed_count < 110:
                    return None, error
        confidence = _calibrated_confidence(error, support, margin, allowed_count, layer)
        if grad_sim is not None:
            if grad_sim >= 0.55:
                confidence = round(min(0.99, confidence + 0.03), 3)
            elif grad_sim < 0.35:
                confidence = round(max(0.55, confidence - 0.08), 3)
        # Build calibrated top-3 kind_options (sum <= 1.0, leaving residual probability for unseen icons).
        top_cands = candidates[:3]
        weights_raw = [float(np.exp(-max(0.0, row[0] - error) / 3.8)) for row in top_cands]
        # Residual mass shrinks as confidence and margin increase.
        residual = max(0.01, (1.0 - confidence) * 0.75)
        w_sum = sum(weights_raw) / max(0.15, 1.0 - residual)
        kind_options = [
            {"kind": int(row[3]), "probability": round(w / w_sum, 4)}
            for row, w in zip(top_cands, weights_raw)
        ]
        ironclad = (
            (
                (confidence >= 0.78 and allowed_count >= 72 and margin >= 7.0)
                or (confidence >= 0.72 and allowed_count >= 52 and error <= 8.8 and support >= 0.92 and margin >= 11.5)
            )
            and (grad_sim is None or grad_sim >= 0.30)
        )
        bright_blockers = sorted(idx for tag, idx in hit_occluders if tag == "card")
        hint_blockers = sorted(idx for tag, idx in hit_occluders if tag == "hint")
        hint2_blockers = sorted(idx for tag, idx in hit_occluders if tag == "hint2")
        hint3_blockers = sorted(idx for tag, idx in hit_occluders if tag == "hint3")
        return {
            "x": x,
            "y": y,
            "kind": kind,
            "blockers": bright_blockers,
            "_hint_blockers": hint_blockers,
            "_hint2_blockers": hint2_blockers,
            "_hint3_blockers": hint3_blockers,
            "layer": layer,
            "confidence": confidence,
            "certainty_tier": "ironclad" if ironclad else "probabilistic",
            "kind_options": kind_options,
            "allowed_pixels": allowed_count,
            "fit": round(error, 2),
            "matching_pixels": round(support, 3),
            "grad_sim": round(grad_sim, 3) if grad_sim is not None else None,
            "cover": 0.2,
        }, error

    fine_offsets = ((-1, 0), (1, 0), (0, -1), (0, 1), (-2, 0), (2, 0), (0, -2), (0, 2))

    def probe_anchor(x, y, occluders, tinted_stack, layer, column_scan=False):
        # Coarse-to-fine: evaluate (0, 0) first; only run 8-neighbor 1-2px refinement if near a dark tile.
        hit0, raw_err = measure_patch(x, y, occluders, tinted_stack, layer, column_scan=column_scan)
        hits = [hit0] if hit0 is not None else []
        if hit0 is not None or raw_err <= 20.5:
            for dx, dy in fine_offsets:
                hit, _ = measure_patch(x + dx, y + dy, occluders, tinted_stack, layer, column_scan=column_scan)
                if hit is not None:
                    hits.append(hit)
        return min(hits, key=lambda item: item["fit"]) if hits else None

    # --- Pass 1: Layer-1 dark tiles (directly occluded by bright layer-0 cards) ---
    anchors_l1 = [(int(x), int(y)) for y in ys for x in xs]
    # Also probe card-anchored vertical/horizontal stack offsets across the full board (including tight slivers).
    stack_offsets = (
        (0, -29), (0, -24), (0, -20), (0, -16), (0, -13), (0, -11),
        (0, 13), (0, 16), (0, 20), (0, 24), (0, 29),
        (-29, 0), (-22, 0), (-16, 0), (-13, 0), (13, 0), (16, 0), (22, 0), (29, 0),
    )
    for card in canon_cards:
        cx, cy = round(card["x"]), round(card["y"])
        for dx, dy in stack_offsets:
            ax, ay = cx + dx, cy + dy
            if not (BOARD[0] - 10 <= ax <= BOARD[2] + 10 and BOARD[1] - 30 <= ay <= BOARD[3] + 10):
                continue
            if not any(abs(ax - ox) <= 3 and abs(ay - oy) <= 3 for ox, oy in anchors_l1):
                anchors_l1.append((ax, ay))

    raw_l1 = []
    for x, y in anchors_l1:
        if any(abs(x - card["x"]) < 6 and abs(y - card["y"]) < 6 for card in canon_cards):
            continue
        neighbors = [("card", i, card) for i, card in enumerate(canon_cards)
                     if abs(x - card["x"]) <= 54 and abs(y - card["y"]) <= 54]
        if not neighbors:
            continue
        best = probe_anchor(x, y, neighbors, tinted_l1, layer=1)
        if best is not None:
            raw_l1.append(best)

    def _is_col_continuation(hit):
        return any(
            abs(hit["x"] - canon_cards[bi]["x"]) <= 6 and -35 <= hit["y"] - canon_cards[bi]["y"] <= -10
            for bi in hit["blockers"]
        )

    raw_l1.sort(key=lambda hit: (
        0 if (_is_col_continuation(hit) and hit["fit"] <= 7.5) else 1,
        hit["fit"],
        -hit["matching_pixels"],
        len(hit["blockers"]),
    ))
    l1_hints = []
    for hit in raw_l1:
        if any(abs(hit["x"] - kept["x"]) < 50 and abs(hit["y"] - kept["y"]) < 52 for kept in l1_hints):
            continue
        hit.pop("_hint_blockers", None)
        hit.pop("_hint2_blockers", None)
        hit.pop("_hint3_blockers", None)
        hit["parent_nodes"] = list(hit["blockers"])
        l1_hints.append(hit)
    l1_hints.sort(key=lambda hit: (hit["y"], hit["x"]))

    # --- Pass 2: Layer-2 dark tiles (dark-on-dark occluded by Layer-1 hints) ---
    l2_hints = []
    n_cards = len(canon_cards)
    if l1_hints:
        l2_offsets = (
            (0, -29), (0, -24), (0, -20), (0, 29),
            (-29, 0), (29, 0), (-29, -29), (29, -29), (-29, 29), (29, 29),
        )
        anchors_l2 = []
        for h in l1_hints:
            hx, hy = int(h["x"]), int(h["y"])
            for dx, dy in l2_offsets:
                ax, ay = hx + dx, hy + dy
                if not (BOARD[0] - 10 <= ax <= BOARD[2] + 10 and BOARD[1] - 30 <= ay <= BOARD[3] + 10):
                    continue
                if any(abs(ax - card["x"]) < 10 and abs(ay - card["y"]) < 10 for card in canon_cards):
                    continue
                if any(abs(ax - lh["x"]) < 10 and abs(ay - lh["y"]) < 10 for lh in l1_hints):
                    continue
                if not any(abs(ax - ox) <= 3 and abs(ay - oy) <= 3 for ox, oy in anchors_l2):
                    anchors_l2.append((ax, ay))

        raw_l2 = []
        for x, y in anchors_l2:
            occluders = [
                ("card", i, card) for i, card in enumerate(canon_cards)
                if abs(x - card["x"]) <= 54 and abs(y - card["y"]) <= 54
            ] + [
                ("hint", hi, lh) for hi, lh in enumerate(l1_hints)
                if abs(x - lh["x"]) <= 54 and abs(y - lh["y"]) <= 54
            ]
            if not any(tag == "hint" for tag, _, _ in occluders):
                continue
            best = probe_anchor(x, y, occluders, tinted_l2, layer=2)
            if best is not None:
                raw_l2.append(best)

        raw_l2.sort(key=lambda hit: (hit["fit"], -hit["matching_pixels"], len(hit["_hint_blockers"])))
        for hit in raw_l2:
            if any(abs(hit["x"] - kept["x"]) < 50 and abs(hit["y"] - kept["y"]) < 52 for kept in l2_hints):
                continue
            hint_parents = hit.pop("_hint_blockers")
            hit.pop("_hint2_blockers", None)
            hit.pop("_hint3_blockers", None)
            direct_bright = hit["blockers"]
            # Transitive bright card blockers keep `blockers` 100% backwards-compatible (bright card indices).
            transitive_bright = sorted(set(direct_bright).union(
                *(l1_hints[hi]["blockers"] for hi in hint_parents)
            ))
            hit["blocker_hints"] = hint_parents
            hit["blockers"] = transitive_bright
            hit["parent_nodes"] = sorted(set(direct_bright) | {n_cards + hi for hi in hint_parents})
            l2_hints.append(hit)
        l2_hints.sort(key=lambda hit: (hit["y"], hit["x"]))

    # --- Pass 3: Layer-3 dark tiles (occluded by Layer-2 hints) ---
    l3_hints = []
    if l2_hints:
        l3_offsets = ((0, -29), (0, -24), (-29, 0), (29, 0), (0, 29))
        anchors_l3 = []
        for h2 in l2_hints:
            hx, hy = int(h2["x"]), int(h2["y"])
            for dx, dy in l3_offsets:
                ax, ay = hx + dx, hy + dy
                if not (BOARD[0] - 10 <= ax <= BOARD[2] + 10 and BOARD[1] - 30 <= ay <= BOARD[3] + 10):
                    continue
                if any(abs(ax - t["x"]) < 10 and abs(ay - t["y"]) < 10 for t in (*canon_cards, *l1_hints, *l2_hints)):
                    continue
                if not any(abs(ax - ox) <= 3 and abs(ay - oy) <= 3 for ox, oy in anchors_l3):
                    anchors_l3.append((ax, ay))

        raw_l3 = []
        for x, y in anchors_l3:
            occluders = [
                ("card", i, card) for i, card in enumerate(canon_cards)
                if abs(x - card["x"]) <= 54 and abs(y - card["y"]) <= 54
            ] + [
                ("hint", hi, lh) for hi, lh in enumerate(l1_hints)
                if abs(x - lh["x"]) <= 54 and abs(y - lh["y"]) <= 54
            ] + [
                ("hint2", h2i, h2) for h2i, h2 in enumerate(l2_hints)
                if abs(x - h2["x"]) <= 54 and abs(y - h2["y"]) <= 54
            ]
            if not any(tag == "hint2" for tag, _, _ in occluders):
                continue
            best = probe_anchor(x, y, occluders, tinted_l3, layer=3)
            if best is not None:
                raw_l3.append(best)

        n_l1 = len(l1_hints)
        raw_l3.sort(key=lambda hit: (hit["fit"], -hit["matching_pixels"], len(hit["_hint2_blockers"])))
        for hit in raw_l3:
            if any(abs(hit["x"] - kept["x"]) < 50 and abs(hit["y"] - kept["y"]) < 52 for kept in l3_hints):
                continue
            l1_parents = hit.pop("_hint_blockers")
            l2_parents = hit.pop("_hint2_blockers")
            hit.pop("_hint3_blockers", None)
            direct_bright = hit["blockers"]
            transitive_bright = sorted(set(direct_bright).union(
                *(l1_hints[hi]["blockers"] for hi in l1_parents),
                *(l2_hints[h2i]["blockers"] for h2i in l2_parents),
            ))
            blocker_hint_indices = sorted(set(l1_parents) | {n_l1 + h2i for h2i in l2_parents})
            hit["blocker_hints"] = blocker_hint_indices
            hit["blockers"] = transitive_bright
            hit["parent_nodes"] = sorted(set(direct_bright) | {n_cards + idx for idx in blocker_hint_indices})
            l3_hints.append(hit)
        l3_hints.sort(key=lambda hit: (hit["y"], hit["x"]))

    # --- Pass 4: Layer-4 dark tiles (occluded by Layer-3 hints) ---
    l4_hints = []
    if l3_hints:
        l4_offsets = ((0, -29), (0, -24), (-29, 0), (29, 0), (0, 29))
        anchors_l4 = []
        for h3 in l3_hints:
            hx, hy = int(h3["x"]), int(h3["y"])
            for dx, dy in l4_offsets:
                ax, ay = hx + dx, hy + dy
                if not (BOARD[0] - 10 <= ax <= BOARD[2] + 10 and BOARD[1] - 30 <= ay <= BOARD[3] + 10):
                    continue
                if any(abs(ax - t["x"]) < 10 and abs(ay - t["y"]) < 10
                       for t in (*canon_cards, *l1_hints, *l2_hints, *l3_hints)):
                    continue
                if not any(abs(ax - ox) <= 3 and abs(ay - oy) <= 3 for ox, oy in anchors_l4):
                    anchors_l4.append((ax, ay))

        raw_l4 = []
        for x, y in anchors_l4:
            occluders = [
                ("card", i, card) for i, card in enumerate(canon_cards)
                if abs(x - card["x"]) <= 54 and abs(y - card["y"]) <= 54
            ] + [
                ("hint", hi, lh) for hi, lh in enumerate(l1_hints)
                if abs(x - lh["x"]) <= 54 and abs(y - lh["y"]) <= 54
            ] + [
                ("hint2", h2i, h2) for h2i, h2 in enumerate(l2_hints)
                if abs(x - h2["x"]) <= 54 and abs(y - h2["y"]) <= 54
            ] + [
                ("hint3", h3i, h3) for h3i, h3 in enumerate(l3_hints)
                if abs(x - h3["x"]) <= 54 and abs(y - h3["y"]) <= 54
            ]
            if not any(tag == "hint3" for tag, _, _ in occluders):
                continue
            best = probe_anchor(x, y, occluders, tinted_l4, layer=4)
            if best is not None:
                raw_l4.append(best)

        n_l1 = len(l1_hints)
        n_l2 = len(l2_hints)
        raw_l4.sort(key=lambda hit: (hit["fit"], -hit["matching_pixels"], len(hit["_hint3_blockers"])))
        for hit in raw_l4:
            if any(abs(hit["x"] - kept["x"]) < 50 and abs(hit["y"] - kept["y"]) < 52 for kept in l4_hints):
                continue
            l1_parents = hit.pop("_hint_blockers")
            l2_parents = hit.pop("_hint2_blockers")
            l3_parents = hit.pop("_hint3_blockers")
            direct_bright = hit["blockers"]
            transitive_bright = sorted(set(direct_bright).union(
                *(l1_hints[hi]["blockers"] for hi in l1_parents),
                *(l2_hints[h2i]["blockers"] for h2i in l2_parents),
                *(l3_hints[h3i]["blockers"] for h3i in l3_parents),
            ))
            blocker_hint_indices = sorted(
                set(l1_parents) | {n_l1 + h2i for h2i in l2_parents} | {n_l1 + n_l2 + h3i for h3i in l3_parents}
            )
            hit["blocker_hints"] = blocker_hint_indices
            hit["blockers"] = transitive_bright
            hit["parent_nodes"] = sorted(set(direct_bright) | {n_cards + idx for idx in blocker_hint_indices})
            l4_hints.append(hit)
        l4_hints.sort(key=lambda hit: (hit["y"], hit["x"]))

    accepted = [*l1_hints, *l2_hints, *l3_hints, *l4_hints]
    for h in accepted:
        h.setdefault("unknown_blockers", 0)

    # --- Pass 5: Full vertical column scan up to L12 (independent of unrecognized intermediate dark tiles) ---
    col_hits = []
    for ci, card in enumerate(canon_cards):
        if card["y"] >= 645:
            continue
        cx, cy = float(card["x"]), float(card["y"])
        ax = round(cx)
        for k in range(1, 13):
            ay = round(cy - k * col_pitch_y)
            if ay < BOARD[1] + 18:
                break
            # Stop if another bright card sits at or above this column slot.
            if any(abs(c["x"] - ax) < 42 and c["y"] < cy and ay <= c["y"] + 15 for c in canon_cards):
                break
            strip = canonical[max(0, ay - 24):max(0, ay + 2), max(0, ax - 20):min(canon_w, ax + 20)]
            if _dark_tile_fraction(strip) < 0.12:
                break
            if any(abs(ax - kept["x"]) < 46 and abs(ay - kept["y"]) < 48 for kept in accepted):
                continue
            occluders = [
                ("card", i, c) for i, c in enumerate(canon_cards)
                if abs(ax - c["x"]) <= 54 and abs(ay - c["y"]) <= 54
            ]
            if k >= 2:
                front_y = cy - (k - 1) * col_pitch_y
                occluders.append(("virtual", -1, {"x": cx, "y": front_y}))
            stack = tinted_l1 if k == 1 else tinted_l2
            best = probe_anchor(ax, ay, occluders, stack, layer=k, column_scan=True)
            if best is not None:
                best.pop("_hint_blockers", None)
                best.pop("_hint2_blockers", None)
                best.pop("_hint3_blockers", None)
                best["_col_base"] = ci
                best["_col_step"] = k
                col_hits.append(best)

    if col_hits:
        col_hits.sort(key=lambda hit: (hit["fit"], -hit["matching_pixels"]))
        kept_col = []
        for hit in col_hits:
            if any(abs(hit["x"] - kept["x"]) < 50 and abs(hit["y"] - kept["y"]) < 52 for kept in (*accepted, *kept_col)):
                continue
            kept_col.append(hit)
        # Append in ascending (layer, y, x) order without shifting Pass 1-4 indices!
        kept_col.sort(key=lambda hit: (hit["layer"], hit["y"], hit["x"]))
        base_n = len(accepted)
        accepted.extend(kept_col)
        for hi in range(base_n, len(accepted)):
            hit = accepted[hi]
            base_ci = hit.pop("_col_base", None)
            hit.pop("_col_step", None)
            if base_ci is None:
                continue
            hx, hy = float(hit["x"]), float(hit["y"])
            # Find nearest lower recognized node in the same column (preferring recognized hint over bright base card).
            best_parent_hint = None
            best_hint_dy = 9999.0
            for other_i in range(hi):
                other = accepted[other_i]
                if abs(other["x"] - hx) <= 18 and other["y"] > hy + 10:
                    dy = float(other["y"] - hy)
                    if dy < best_hint_dy:
                        best_hint_dy = dy
                        best_parent_hint = other_i
            best_card_dy = float(canon_cards[base_ci]["y"] - hy)
            best_parent_card = base_ci
            for ci2, c2 in enumerate(canon_cards):
                if abs(c2["x"] - hx) <= 18 and c2["y"] > hy + 10:
                    dy = float(c2["y"] - hy)
                    if dy < best_card_dy:
                        best_card_dy = dy
                        best_parent_card = ci2
            if best_parent_hint is not None and best_hint_dy < best_card_dy:
                gap_steps = max(1, round(best_hint_dy / col_pitch_y))
                parent_h = accepted[best_parent_hint]
                hit["unknown_blockers"] = max(0, gap_steps - 1)
                hit["blocker_hints"] = [best_parent_hint]
                hit["blockers"] = sorted(set(hit["blockers"]) | set(parent_h["blockers"]) | {best_parent_card})
                hit["parent_nodes"] = [n_cards + best_parent_hint]
            else:
                gap_steps = max(1, round(best_card_dy / col_pitch_y))
                hit["unknown_blockers"] = max(0, gap_steps - 1)
                hit["blockers"] = sorted(set(hit["blockers"]) | {best_parent_card})
                hit["parent_nodes"] = [best_parent_card]

    # Apply online occlusion self-calibration overrides for dark tiles that previously failed to flip bright.
    if occlusion_overrides:
        for h in accepted:
            for ov in occlusion_overrides:
                if abs(h["x"] - ov["x"]) <= 14 and abs(h["y"] - ov["y"]) <= 14:
                    h["unknown_blockers"] = max(int(h.get("unknown_blockers", 0)), int(ov.get("extra_unknown", 1)))
                    h["certainty_tier"] = "probabilistic"
                    h["confidence"] = min(float(h.get("confidence", 0.85)), 0.82)
                    break

    if layout.is_identity:
        return accepted
    mapped = []
    for hit in accepted:
        fx, fy = layout.to_frame(hit["x"], hit["y"])
        mapped.append({**hit, "x": fx, "y": fy})
    return mapped


def load_frame(path):
    data = np.fromfile(Path(path), dtype=np.uint8)
    return cv2.imdecode(data, cv2.IMREAD_COLOR)


def describe(cards, tray, move, rankings=(), **extra):
    return {"visible": len(cards), "tray": tray.total(), "move": move,
            "candidates": [card for card in cards if add_card(tray, card["kind"]).total() < 7] if move is None else [],
            "groups": sorted(Counter(card["kind"] for card in cards).values(), reverse=True),
            "rankings": list(rankings), **extra}


def _memory_stats(memory, theme, groups):
    if not memory:
        return {"seen_kinds": len(groups), "cleared_counts": {}, "cleared_total": 0}
    cleared = memory.get("cleared", {}).get(theme, {}) if theme else {}
    return {
        "seen_kinds": len(groups),
        "cleared_counts": dict(cleared),
        "cleared_total": int(sum(int(v) for v in cleared.values())),
    }


def _attach_ranking_metadata(rankings, hints, paths, belief=None):
    cand_belief = belief.get("candidates", {}) if belief else {}
    for row in rankings:
        row["dark_reveals"] = [
            hint for hint in hints
            if row["index"] in hint.get("parent_nodes", hint["blockers"])
        ]
        if row["index"] in paths:
            row["unlock"] = paths[row["index"]]
        if row["index"] in cand_belief:
            b = cand_belief[row["index"]]
            row["ml_win_prob"] = b["ml_win_prob"]
            row["policy_prob"] = b["policy_prob"]
            row["belief_score"] = b["search_score"]


def _tracked_observation(memory, canonical, layout, theme, cards, hints=None, clicked=None):
    if memory is None:
        return {}

    def canon(card):
        x, y = layout.to_canonical(card["x"], card["y"])
        return {**card, "x": x, "y": y}

    board = canonical[BOARD[1]:TRAY[3], BOARD[0]:BOARD[2]]
    fingerprint = blake2b(board.tobytes(), digest_size=10).hexdigest()
    canonical_cards = [canon(card) for card in cards]
    canonical_hints = [canon(hint) for hint in hints] if hints is not None else None
    target = layout.to_canonical(*clicked) if clicked else None
    stats = tracking.observe(memory, theme, canonical_cards, canonical_hints, fingerprint, clicked=target)
    for card, tracked in zip(cards, canonical_cards):
        card["track_id"] = tracked["track_id"]
    if hints is not None:
        for hint, tracked in zip(hints, canonical_hints):
            for key in ("confidence", "kind_options", "frames_seen"):
                hint[key] = tracked[key]
    return stats


def _is_blind_imbalance_triple(cards, tray, move):
    """True when tray is nearly empty (<=1), center triple is shallow, and blind piles are still dangerously tall."""
    if not move or move.get("strategy") != "visible_triple" or tray.total() > 1 or len(cards) < 8:
        return False
    pick_c = move["card"]
    if tray[pick_c["kind"]] > 0:
        return False
    if int(pick_c.get("blind_pile_len", 0)) > 0 or float(pick_c.get("stack_depth", 0.0)) >= 2.2:
        return False
    if move.get("unlock") and move["unlock"].get("triples_cleared", 0) >= 2:
        return False
    blind_lens = [int(c.get("blind_pile_len", 0)) for c in cards]
    max_bp = max(blind_lens, default=0)
    total_bp = sum(blind_lens)
    return max_bp >= 6 and total_bp >= 10


def _needs_long_search(cards, tray, move, recovery, *, opening=False, deep=False):
    if not cards or (move and move["strategy"] == "endgame_exact"):
        return False
    if not deep and not recovery and not opening and not (tray.total() >= 4 or (
            move is not None and move["strategy"] not in {"visible_triple", "forced"})):
        return False
    if deep and move and move["strategy"] == "forced":
        return False
    if deep and move and move["strategy"] == "visible_triple":
        k_vis = move["card"]["kind"]
        if tray[k_vis] == 2:
            return False
        if tray[k_vis] == 1 and sum(1 for c in cards if c["kind"] == k_vis) >= 2 and tray.total() <= 5:
            return False
        # When tray <= 2, deep search can challenge a visible_triple either for Surface Rescue Buffer
        # (flat surface triple while tall stacks exist) OR Mid-Game Blind-Pile Co-Balancing (tray <= 1,
        # shallow non-blind triple while huge blind piles >= 6 remain untouched).
        if tray.total() <= 2 and len(cards) >= 6:
            if _is_blind_imbalance_triple(cards, tray, move):
                return True
            max_h = max(
                (float(c.get("stack_depth", 0.0)) + 0.45 * int(c.get("blind_pile_len", 0)) for c in cards),
                default=0.0,
            )
            pick_c = move["card"]
            pick_h = float(pick_c.get("stack_depth", 0.0)) + 0.45 * int(pick_c.get("blind_pile_len", 0))
            if not (max_h >= 1.5 and pick_h < 0.25):
                return False
    return True


def _adaptive_move(cards, tray, hints, blind_piles, rankings, paths, move, recovery,
                   *, opening=False, samples=None, deep=False, fight_to_end=False, prop_alert=False):
    if not _needs_long_search(cards, tray, move, recovery, opening=opening, deep=deep):
        return move, None
    ironclad_unlock = bool(
        move
        and move.get("unlock")
        and move["unlock"]["peak"] <= 5
        and all(
            float(tile.get("confidence", 1.0)) >= 0.78
            and tile.get("certainty_tier", "ironclad") != "probabilistic"
            and int(tile.get("unknown_blockers", 0)) == 0
            for tile in move["unlock"]["path"]
        )
    )
    if deep and recovery and ironclad_unlock:
        result = long_search.search(
            cards, tray, hints, blind_piles, rankings, paths,
            recovery=recovery, opening=opening, samples=samples[:32] if samples else None,
            deep=False, fight_to_end=fight_to_end,
        )
        for row in rankings:
            candidate = result["candidates"].get(row["index"])
            if candidate:
                row["long_search"] = candidate
        return move, result
    result = long_search.search(
        cards, tray, hints, blind_piles, rankings, paths,
        recovery=recovery, opening=opening, samples=samples,
        deep=deep, fight_to_end=fight_to_end,
    )
    for row in rankings:
        candidate = result["candidates"].get(row["index"])
        if candidate:
            row["long_search"] = candidate
    challenger = result["move"]
    if opening and challenger:
        confirmed = challenger.get("opening_evidence") == "visible"
        if confirmed or tray.total() <= 2 or challenger.get("first_clear_rate", 0.0) >= 0.33:
            return challenger, result
    # Urgent pair completion or already-committed visible triple in tray must never be abandoned.
    if move and move["strategy"] == "visible_triple":
        k_vis = move["card"]["kind"]
        if tray[k_vis] == 2:
            return move, result
        if tray[k_vis] == 1 and sum(1 for c in cards if c["kind"] == k_vis) >= 2 and tray.total() <= 5:
            return move, result
        # Surface Rescue Buffer & Mid-Game Blind-Pile Co-Balancing:
        if deep and tray.total() <= 2 and len(cards) >= 6:
            if _is_blind_imbalance_triple(cards, tray, move) and challenger:
                ch_bp = int(challenger["card"].get("blind_pile_len", 0))
                if ch_bp >= 5 and challenger.get("cvar25", 0.0) >= 0.30:
                    return challenger, result
            max_h = max((float(c.get("stack_depth", 0.0)) + 0.45 * int(c.get("blind_pile_len", 0)) for c in cards), default=0.0)
            pick_c = move["card"]
            pick_h = float(pick_c.get("stack_depth", 0.0)) + 0.45 * int(pick_c.get("blind_pile_len", 0))
            if max_h >= 1.5 and pick_h < 0.25 and challenger and challenger.get("cvar25", 0.0) >= 0.35:
                return challenger, result
            return move, result
    # Only allow ironclad dark-tile chains to bypass long search.
    if move and move.get("unlock") and move["unlock"]["peak"] <= 5:
        positions = move["unlock"]["path"]
        if all(
            float(tile.get("confidence", 1.0)) >= 0.78
            and tile.get("certainty_tier", "ironclad") != "probabilistic"
            and int(tile.get("unknown_blockers", 0)) == 0
            for tile in positions
        ):
            return move, result

    # Prop-alert mode: if deep search detects an extreme crunch with rescue headroom remaining,
    # pause cleanly so the user can use Shuffle / Remove-3 before slots are exhausted.
    if prop_alert and result.get("prop_alert", {}).get("triggered"):
        return None, result

    if move and add_card(tray, move["card"]["kind"]).total() >= 6:
        target = move["card"]
        index = next((i for i, card in enumerate(cards) if card == target), -1)
        after = add_card(tray, target["kind"])
        visible_completion = any(after[card["kind"]] == 2 for i, card in enumerate(cards) if i != index)
        if not visible_completion:
            rate = result["candidates"].get(index, {}).get("next_legal", 0.0)
            if rate < 0.55:
                move = None
    if opening:
        if move and add_card(tray, move["card"]["kind"]).total() >= 5:
            return None, result
        return move, result
    if challenger and result.get("objective") == "next_clear":
        return challenger, result
    if challenger:
        if challenger.get("strategy") == "desperate_fight" and fight_to_end:
            return challenger, result
        # In deep mode, never discard a full 128-224 world CVaR deliberation in favor of a shallow 7-step heuristic!
        shallow_move = move is not None and move.get("strategy") in {
            "simulated_survival", "recovery_simulation", "strategic_dig", "scout", "ml_policy", "belief_mcts",
        }
        if deep and (not move or shallow_move):
            return challenger, result
        if (recovery or move is not None) and (
            not move
            or challenger["sample_dead_rate"] < 0.72
            or (deep and challenger.get("cvar25", 0.0) >= 0.15)
        ):
            return challenger, result
    return move, result


def _adaptive_session(memory, theme, memory_path, tray, cards, hints, blind_piles, rankings, paths, move, recovery,
                      *, deep=False, prop_alert=False, layout=IDENTITY_LAYOUT):
    # In deep mode, never cut off at a short-sighted 1-triple opening mirage — evaluate multi-triple survival from Move 1!
    if deep:
        opening = False
    else:
        opening = tray.total() == 0 if memory is None else (
            memory.setdefault("opening_started", tray.total() == 0)
            and memory.get("triple_count", 0) == 0
        )
    prior = (memory or {}).get("posterior", {})
    particles = prior.get("particles", ()) if prior.get("theme") == theme else ()
    weights = prior.get("weights") if particles else None
    needs_search = _needs_long_search(cards, tray, move, recovery, opening=opening, deep=deep)
    distinct_tray = sum(1 for v in tray.values() if v > 0)
    _, count, _, _, _, _ = long_search.deliberation_profile(
        tray.total(), len(cards), distinct_tray=distinct_tray,
        recovery=recovery, deep=deep, opening=opening,
    )
    sample_n = count if needs_search else (24 if (memory is not None and move is not None and blind_piles) else 0)
    turn = int((memory or {}).get("move_count", 0))
    samples = long_search.sample_worlds(
        cards, tray, hints, blind_piles, sample_n,
        particles=particles, weights=weights,
        seed=18 + turn * 1009,
    ) if (cards and sample_n > 0) else ()
    move, result = _adaptive_move(
        cards, tray, hints, blind_piles, rankings, paths, move, recovery,
        opening=opening, samples=samples, deep=deep,
        fight_to_end=(deep and not prop_alert), prop_alert=prop_alert,
    )
    if memory is not None:
        memory.pop("flip_prediction", None)
        memory.pop("expected_unlocks", None)
        if move:
            index = next((i for i, card in enumerate(cards) if card == move["card"]), None)
            if index is not None:
                posterior.forecast(memory, theme, cards, hints, index, samples)
                canon_cards_rec = [
                    {**c, "x": layout.to_canonical(c["x"], c["y"])[0],
                     "y": layout.to_canonical(c["x"], c["y"])[1]}
                    for c in cards
                ]
                canon_hints_rec = [
                    {**h, "x": layout.to_canonical(h["x"], h["y"])[0],
                     "y": layout.to_canonical(h["x"], h["y"])[1]}
                    for h in hints
                ]
                canon_click_rec = layout.to_canonical(move["card"]["x"], move["card"]["y"])
                tracking.record_expected_unlocks(
                    memory, theme, canon_click_rec, canon_cards_rec, canon_hints_rec, clicked_index=index
                )
        save_memory(memory_path, memory)
    return move, result, prior.get("update", {}) if prior.get("theme") == theme else {}


def _maybe_update_atlas(canonical, theme, update_atlas=False, atlas_path=None):
    if not update_atlas or theme not in ("green", "blue"):
        return None
    try:
        icons24, icons48 = [], []
        for _, _, i24, i48 in components_highres(canonical, BOARD, theme):
            icons24.append(i24)
            icons48.append(i48)
        for _, _, i24, i48 in components_highres(canonical, TRAY, theme, tray=True):
            icons24.append(i24)
            icons48.append(i48)
        if not icons24:
            return None
        atlas_data = atlas.load_atlas(atlas_path)
        updated, added = atlas.merge_observations(atlas_data, theme, icons24, icons48)
        if updated or added:
            atlas.save_atlas(atlas_data, atlas_path)
        return {"updated": updated, "added": added, **atlas.atlas_summary(atlas_path)}
    except (ValueError, OSError):
        return None


_FRAME_CACHE = {}
_BOARD_CACHE = {}


def _file_sig(path):
    abs_path = os.path.abspath(str(path))
    try:
        st = os.stat(abs_path)
        return (abs_path, st.st_mtime_ns, st.st_size)
    except OSError:
        return None


def _cached_load_frame(path):
    sig = _file_sig(path)
    if sig is not None and sig in _FRAME_CACHE:
        return _FRAME_CACHE[sig], sig
    frame = load_frame(path)
    canonical, layout = normalize_frame(frame)
    theme = _detect_theme(canonical)
    entry = (frame, canonical, layout, theme)
    if sig is not None:
        if len(_FRAME_CACHE) >= 4:
            _FRAME_CACHE.pop(next(iter(_FRAME_CACHE)))
        _FRAME_CACHE[sig] = entry
    return entry, sig


def _protos_fingerprint(prototypes):
    if not prototypes:
        return ("none", 0)
    h = blake2b(digest_size=8)
    for proto in prototypes:
        h.update(np.ascontiguousarray(proto, dtype=np.float32).tobytes())
    return (len(prototypes), h.hexdigest())


def _cached_read_board(path, init_protos, *, frame_entry=None, file_sig=None):
    if frame_entry is None:
        frame_entry, file_sig = _cached_load_frame(path)
    frame, canonical, layout, theme = frame_entry
    cache_key = (*file_sig, _protos_fingerprint(init_protos)) if file_sig is not None else None
    if cache_key is not None and cache_key in _BOARD_CACHE:
        cards, tray, groups = _BOARD_CACHE[cache_key]
        return (
            frame,
            canonical,
            layout,
            theme,
            [dict(card) for card in cards],
            Counter(tray),
            list(groups),
        )
    cards, tray, groups = read_board(frame, init_protos)
    if cache_key is not None:
        if len(_BOARD_CACHE) >= 4:
            _BOARD_CACHE.pop(next(iter(_BOARD_CACHE)))
        _BOARD_CACHE[cache_key] = (
            [dict(card) for card in cards],
            Counter(tray),
            list(groups),
        )
    return frame, canonical, layout, theme, cards, tray, groups


def inspect(before_path, after_path=None, x=None, y=None, rank=False, memory_path=None, adaptive=False,
            deep=False, prop_alert=False, use_atlas=None, update_atlas=False, atlas_path=None):
    before_entry, before_sig = _cached_load_frame(before_path)
    frame_before, canonical_before, layout_before, theme = before_entry
    memory = load_memory(memory_path) if memory_path else None
    atlas_enabled = adaptive if use_atlas is None else bool(use_atlas)
    init_protos, theme_atlas = _seed_prototypes(memory, theme, use_atlas=atlas_enabled, atlas_path=atlas_path)
    frame_before, canonical_before, layout_before, theme, cards, tray, groups = _cached_read_board(
        before_path, init_protos, frame_entry=before_entry, file_sig=before_sig
    )

    if after_path:
        target = next((card for card in cards if (card["x"], card["y"]) == (int(x), int(y))), None)
        if target is None:
            raise ValueError("点击坐标未对应到上一帧的可点牌")
        after_entry, after_sig = _cached_load_frame(after_path)
        _, canonical_after, after_layout, theme_after = after_entry
        if theme_after == theme:
            after_protos = groups
        else:
            after_protos, _ = _seed_prototypes(memory, theme_after, use_atlas=atlas_enabled, atlas_path=atlas_path)
        _, canonical_after, after_layout, theme_after, after_cards, after, groups_after = _cached_read_board(
            after_path, after_protos, frame_entry=after_entry, file_sig=after_sig
        )
        expected = add_card(tray, target["kind"])
        verified = after == expected and (not adaptive or theme == theme_after)
        tracked = {}
        if adaptive and verified:
            tracked = _tracked_observation(memory, canonical_after, after_layout, theme_after, after_cards,
                                           clicked=(int(x), int(y)))
            if memory is not None:
                canon_after_cards = [
                    {**c, "x": after_layout.to_canonical(c["x"], c["y"])[0],
                     "y": after_layout.to_canonical(c["x"], c["y"])[1]}
                    for c in after_cards
                ]
                canon_click = layout_before.to_canonical(int(x), int(y))
                tracked["occlusion"] = tracking.calibrate_occlusion(
                    memory, theme_after, canon_click, canon_after_cards
                )
                reveal_tracks = tracked.get("reveal_tracks")
                revealed = None if reveal_tracks is None else [
                    card for card in after_cards if card.get("track_id") in reveal_tracks
                ]
                tracked["posterior"] = posterior.update(memory, theme_after, (int(x), int(y)), revealed,
                                                    {card.get("track_id") for card in after_cards})
                memory["move_count"] = memory.get("move_count", 0) + 1
                if after.total() < tray.total():
                    memory["triple_count"] = memory.get("triple_count", 0) + 1
        if verified and update_atlas:
            tracked["atlas"] = _maybe_update_atlas(canonical_after, theme_after or theme, True, atlas_path)
        if memory is not None:
            cleared_kind = target["kind"] if (verified and after.total() < tray.total()) else None
            if verified or not adaptive:
                _update_memory_bank(memory, theme_after or theme, groups_after, cleared_kind=cleared_kind)
                save_memory(memory_path, memory)
        return {"verified": verified, "expected_slots": expected.total(),
                "observed_slots": after.total(), "tracking": tracked}

    overrides = (memory or {}).get("occlusion_overrides", {}).get(theme, ()) if theme else ()
    hints = hidden_hints(frame_before, cards, groups, theme_atlas=theme_atlas, occlusion_overrides=overrides)
    tracked = _tracked_observation(memory, canonical_before, layout_before, theme, cards, hints) if adaptive else {}
    _annotate_card_depths(cards, hints)
    blind_piles = detect_blind_piles(frame_before, cards)
    mem_stats = _memory_stats(memory, theme, groups)
    paths = unlock_paths(cards, tray, hints)
    if memory is not None:
        _update_memory_bank(memory, theme, groups, hints=hints)
        save_memory(memory_path, memory)
    if update_atlas:
        _maybe_update_atlas(canonical_before, theme, True, atlas_path)

    model = get_model()
    belief = None
    if model is not None and cards:
        belief = belief_search(
            cards, tray, hints=hints, blind_piles=blind_piles,
            memory_stats=mem_stats, chains=paths, model=model,
            worlds=12 if deep else 8, shortlist_k=10 if deep else 8, horizon=16 if deep else 14,
        )
    # First check deterministic visible triples / endgame_exact / Reserve-Buffer (using full DAG & belief).
    move = choose_move(
        cards, tray, minimum=2.0, scores=(), hints=hints, allow_unlock=False,
        paths=paths, blind_piles=blind_piles, memory_stats=mem_stats, belief=belief,
    )
    move_locked = (
        move is not None
        and (not adaptive or not _needs_long_search(cards, tray, move, False, opening=False, deep=deep))
    )
    rankings = None
    if rank or move is None or (deep and not move_locked):
        if move_locked:
            sim_trials = 16
        else:
            sim_trials = 64 if (rank and move is not None) else 96
        rankings = simulation_scores(
            cards, tray, hints, trials=sim_trials, horizon=7,
            blind_piles=blind_piles, memory_stats=mem_stats, paths=paths,
        )
        if model is None and move is None and cards:
            belief = belief_search(
                cards, tray, hints=hints, blind_piles=blind_piles,
                memory_stats=mem_stats, chains=paths, model=None,
                worlds=12 if deep else 8, shortlist_k=10 if deep else 8, horizon=16 if deep else 14,
            )
        _attach_ranking_metadata(rankings, hints, paths, belief=belief)
    if move is None:
        # When tray >= 3 and a dark-tile unlock exists, defer to 2-frame `--recover` so dark pixels
        # are stability-verified before committing; otherwise commit immediately if survival >= 0.55.
        if not (paths and tray.total() >= 3):
            move = choose_move(
                cards, tray, minimum=0.55, scores=rankings, hints=hints,
                allow_unlock=False, paths=paths, blind_piles=blind_piles,
                memory_stats=mem_stats, belief=belief,
            )
    extra_win = {}
    defer_to_recover = move is None and bool(paths) and tray.total() >= 3
    if adaptive and not defer_to_recover:
        move, long_result, fusion = _adaptive_session(
            memory, theme, memory_path, tray, cards, hints, blind_piles,
            rankings or (), paths, move, False, deep=deep, prop_alert=prop_alert,
            layout=layout_before,
        )
        extra_win = {
            "tracking": tracked,
            "long_search": long_result,
            "posterior_update": fusion,
            "atlas": atlas.atlas_summary(atlas_path) if atlas_enabled else None,
            "occlusion_overrides": len(overrides),
        }
        if long_result and long_result.get("prop_alert"):
            extra_win["prop_alert"] = long_result["prop_alert"]
    elif adaptive:
        extra_win = {
            "tracking": tracked,
            "atlas": atlas.atlas_summary(atlas_path) if atlas_enabled else None,
            "occlusion_overrides": len(overrides),
        }
    m_info = model_info()
    if belief is not None:
        extra_win["ml_win_prob"] = belief["v_model"]
    elif model is not None and cards:
        _, _, v_prob = model.predict(cards, tray, hints=hints, memory_stats=mem_stats,
                                      blind_piles=blind_piles, chains=paths)
        extra_win["ml_win_prob"] = round(float(v_prob), 4)
    extra_win["layout"] = {
        "ox": round(float(layout_before.ox), 3),
        "oy": round(float(layout_before.oy), 3),
        "sx": round(float(layout_before.sx), 5),
        "sy": round(float(layout_before.sy), 5),
        "width": int(layout_before.width),
        "height": int(layout_before.height),
    }
    return describe(
        cards, tray, move, rankings or (), hints=hints,
        blind_piles=blind_piles, model=m_info, **extra_win,
    )


def recover(first_path, second_path, scouts=1, memory_path=None, adaptive=False,
            deep=False, prop_alert=False, use_atlas=None, update_atlas=False, atlas_path=None):
    frame_before = load_frame(first_path)
    canonical_before, layout_before = normalize_frame(frame_before)
    theme_before = _detect_theme(canonical_before)
    memory = load_memory(memory_path) if memory_path else None
    atlas_enabled = adaptive if use_atlas is None else bool(use_atlas)
    init_protos, theme_atlas_before = _seed_prototypes(memory, theme_before, use_atlas=atlas_enabled, atlas_path=atlas_path)
    cards_before, tray_before, prototypes = read_board(frame_before, init_protos)

    frame = load_frame(second_path)
    canonical, layout = normalize_frame(frame)
    theme = _detect_theme(canonical)
    if theme == theme_before:
        second_protos, theme_atlas = prototypes, theme_atlas_before
    else:
        second_protos, theme_atlas = _seed_prototypes(memory, theme, use_atlas=atlas_enabled, atlas_path=atlas_path)
    cards, tray, prototypes = read_board(frame, second_protos)

    def tile_signature(card, card_layout):
        cx, cy = card_layout.to_canonical(card["x"], card["y"])
        return (round(cx / 5), round(cy / 5), card["kind"])

    stable = (tray == tray_before
              and sorted(tile_signature(card, layout) for card in cards)
              == sorted(tile_signature(card, layout_before) for card in cards_before))
    if adaptive:
        def points(rows, transform):
            return [{**row, "x": transform.to_canonical(row["x"], row["y"])[0],
                     "y": transform.to_canonical(row["x"], row["y"])[1]} for row in rows]
        stable = theme == theme_before and tray == tray_before and tracking.frames_agree(
            points(cards_before, layout_before), points(cards, layout))
    if not stable:
        return describe(cards, tray, None, stable=False)
    overrides = (memory or {}).get("occlusion_overrides", {}).get(theme, ()) if theme else ()
    hints = hidden_hints(frame, cards, prototypes, theme_atlas=theme_atlas, occlusion_overrides=overrides)
    tracked = _tracked_observation(memory, canonical, layout, theme, cards, hints) if adaptive else {}
    _annotate_card_depths(cards, hints)
    blind_piles = detect_blind_piles(frame, cards)
    mem_stats = _memory_stats(memory, theme, prototypes)
    paths = unlock_paths(cards, tray, hints, max_depth=12, beam_width=72)
    rankings = simulation_scores(
        cards, tray, hints, trials=96 if len(cards) >= 18 else 144, horizon=9,
        blind_piles=blind_piles, memory_stats=mem_stats, paths=paths,
    )
    model = get_model()
    belief = belief_search(
        cards, tray, hints=hints, blind_piles=blind_piles,
        memory_stats=mem_stats, chains=paths, model=model,
        worlds=12 if deep else 8, shortlist_k=10 if deep else 8, horizon=16 if deep else 14,
    ) if cards else None
    _attach_ranking_metadata(rankings, hints, paths, belief=belief)
    move = choose_recovery_move(
        cards, tray, hints, rankings, paths, scouts=scouts,
        blind_piles=blind_piles, memory_stats=mem_stats, belief=belief,
    )
    if memory is not None:
        _update_memory_bank(memory, theme, prototypes, hints=hints)
        save_memory(memory_path, memory)
    if update_atlas:
        _maybe_update_atlas(canonical, theme, True, atlas_path)
    extra_win = {"ml_win_prob": belief["v_model"]} if (belief and belief.get("model_loaded")) else {}
    if adaptive:
        move, long_result, fusion = _adaptive_session(
            memory, theme, memory_path, tray, cards, hints, blind_piles,
            rankings, paths, move, True, deep=deep, prop_alert=prop_alert,
            layout=layout,
        )
        extra_win.update({
            "tracking": tracked,
            "long_search": long_result,
            "posterior_update": fusion,
            "atlas": atlas.atlas_summary(atlas_path) if atlas_enabled else None,
            "occlusion_overrides": len(overrides),
        })
        if long_result and long_result.get("prop_alert"):
            extra_win["prop_alert"] = long_result["prop_alert"]
    extra_win["layout"] = {
        "ox": round(float(layout.ox), 3),
        "oy": round(float(layout.oy), 3),
        "sx": round(float(layout.sx), 5),
        "sy": round(float(layout.sy), 5),
        "width": int(layout.width),
        "height": int(layout.height),
    }
    return describe(
        cards, tray, move, rankings, stable=True, hints=hints,
        blind_piles=blind_piles, model=model_info(), **extra_win,
    )


def _parse_cli_args(argv):
    memory_path = None
    atlas_path = None
    adaptive = False
    deep = os.environ.get("TILE_DEEP_SEARCH", "").strip().lower() in {"1", "true", "yes"}
    prop_alert = False
    update_atlas = False
    cleaned = []
    idx = 0
    while idx < len(argv):
        arg = argv[idx]
        if arg == "--adaptive":
            adaptive = True
            idx += 1
        elif arg == "--deep":
            deep = True
            adaptive = True
            idx += 1
        elif arg == "--prop-alert":
            prop_alert = True
            idx += 1
        elif arg == "--update-atlas":
            update_atlas = True
            idx += 1
        elif arg == "--atlas":
            if idx + 1 >= len(argv):
                raise ValueError("--atlas 缺少文件路径参数")
            atlas_path = argv[idx + 1]
            idx += 2
        elif arg.startswith("--atlas="):
            atlas_path = arg.split("=", 1)[1]
            idx += 1
        elif arg == "--memory":
            if idx + 1 >= len(argv):
                raise ValueError("--memory 缺少文件路径参数")
            memory_path = argv[idx + 1]
            idx += 2
        elif arg.startswith("--memory="):
            memory_path = arg.split("=", 1)[1]
            idx += 1
        else:
            cleaned.append(arg)
            idx += 1
    if not cleaned:
        raise ValueError("缺少截图路径参数")
    return cleaned, memory_path, adaptive, deep, prop_alert, update_atlas, atlas_path


def _dispatch_cli(argv):
    args, mem_path, adaptive, deep, prop_alert, update_atlas, atlas_path = _parse_cli_args(argv)
    kwargs = {
        "memory_path": mem_path,
        "adaptive": adaptive,
        "deep": deep,
        "prop_alert": prop_alert,
        "update_atlas": update_atlas,
        "atlas_path": atlas_path,
    }
    if args[0] == "--recover":
        return recover(args[1], args[2], int(args[3]) if len(args) > 3 else 1, **kwargs)
    if args[0] == "--rank":
        return inspect(args[1], rank=True, **kwargs)
    return inspect(*args, **kwargs)


def _worker_loop():
    for raw in sys.stdin:
        line = raw.strip()
        if not line:
            continue
        req_id = None
        try:
            payload = json.loads(line)
            req_id = payload.get("id")
            result = _dispatch_cli(payload.get("args") or [])
            sys.stdout.write(json.dumps({"id": req_id, "ok": True, "result": result}, ensure_ascii=False) + "\n")
            sys.stdout.flush()
        except Exception as error:
            sys.stdout.write(json.dumps({"id": req_id, "ok": False, "error": str(error)}, ensure_ascii=False) + "\n")
            sys.stdout.flush()


if __name__ == "__main__":
    if len(sys.argv) >= 2 and sys.argv[1] == "--worker":
        _worker_loop()
        sys.exit(0)
    try:
        result = _dispatch_cli(sys.argv[1:])
        print(json.dumps(result, ensure_ascii=False))
    except (ValueError, OSError) as error:
        print(json.dumps({"error": str(error)}, ensure_ascii=False))
        sys.exit(2)
