"""Persistent cross-game high-resolution Global Icon Atlas for WeChat tile matching."""
from pathlib import Path
import os
import tempfile

import cv2
import numpy as np

DEFAULT_ATLAS_PATH = Path(__file__).resolve().with_name("icon_atlas.npz")
_ATLAS_CACHE = {"path": None, "mtime": None, "data": None}


def compute_grad48(icon48):
    """Compute illumination-invariant normalized Sobel gradient magnitude on a 48x48 BGR tile."""
    arr = np.asarray(icon48, dtype=np.float32)
    if arr.shape[:2] != (48, 48):
        arr = cv2.resize(arr, (48, 48), interpolation=cv2.INTER_AREA)
    gray = 0.114 * arr[:, :, 0] + 0.587 * arr[:, :, 1] + 0.299 * arr[:, :, 2]
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    mag = np.sqrt(gx * gx + gy * gy)
    # Suppress outer 2px border bevels so only interior icon strokes drive similarity.
    mag[:2, :] = 0.0
    mag[-2:, :] = 0.0
    mag[:, :2] = 0.0
    mag[:, -2:] = 0.0
    return mag.astype(np.float32)


def empty_atlas():
    return {
        "green": {"icons24": [], "icons48": [], "grads48": [], "counts": []},
        "blue": {"icons24": [], "icons48": [], "grads48": [], "counts": []},
    }


def _theme_from_npz(npz, theme):
    k24 = f"{theme}_icons24"
    k48 = f"{theme}_icons48"
    kg = f"{theme}_grads48"
    kc = f"{theme}_counts"
    if k24 not in npz:
        return {"icons24": [], "icons48": [], "grads48": [], "counts": []}
    arr24 = npz[k24].astype(np.float32)
    n = int(arr24.shape[0]) if arr24.ndim == 4 else 0
    if n == 0:
        return {"icons24": [], "icons48": [], "grads48": [], "counts": []}
    if k48 in npz and npz[k48].shape[0] == n:
        arr48 = npz[k48].astype(np.float32)
    else:
        arr48 = np.stack([cv2.resize(arr24[i], (48, 48), interpolation=cv2.INTER_CUBIC) for i in range(n)], axis=0)
    if kg in npz and npz[kg].shape[0] == n:
        grads = npz[kg].astype(np.float32)
    else:
        grads = np.stack([compute_grad48(arr48[i]) for i in range(n)], axis=0)
    if kc in npz and npz[kc].shape[0] == n:
        counts = [int(x) for x in npz[kc]]
    else:
        counts = [1] * n
    return {
        "icons24": [arr24[i].copy() for i in range(n)],
        "icons48": [arr48[i].copy() for i in range(n)],
        "grads48": [grads[i].copy() for i in range(n)],
        "counts": counts,
    }


def load_atlas(path=None):
    """Load persistent cross-game icon atlas from disk with mtime caching."""
    atlas_path = Path(path) if path is not None else Path(os.environ.get("TILE_ATLAS_PATH", str(DEFAULT_ATLAS_PATH)))
    try:
        mtime = os.path.getmtime(atlas_path)
    except OSError:
        return empty_atlas()
    if _ATLAS_CACHE["path"] == str(atlas_path) and _ATLAS_CACHE["mtime"] == mtime and _ATLAS_CACHE["data"] is not None:
        return _clone_atlas(_ATLAS_CACHE["data"])
    try:
        with np.load(atlas_path, allow_pickle=False) as npz:
            data = {
                "green": _theme_from_npz(npz, "green"),
                "blue": _theme_from_npz(npz, "blue"),
            }
        _ATLAS_CACHE.update({"path": str(atlas_path), "mtime": mtime, "data": _clone_atlas(data)})
        return data
    except (OSError, ValueError, KeyError):
        return empty_atlas()


def _clone_atlas(data):
    out = {}
    for theme in ("green", "blue"):
        entry = data.get(theme) or {}
        out[theme] = {
            "icons24": [a.copy() for a in entry.get("icons24", ())],
            "icons48": [a.copy() for a in entry.get("icons48", ())],
            "grads48": [a.copy() for a in entry.get("grads48", ())],
            "counts": list(entry.get("counts", ())),
        }
    return out


def save_atlas(data, path=None):
    """Atomically save the persistent icon atlas to disk."""
    atlas_path = Path(path) if path is not None else Path(os.environ.get("TILE_ATLAS_PATH", str(DEFAULT_ATLAS_PATH)))
    atlas_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {}
    for theme in ("green", "blue"):
        entry = data.get(theme) or {}
        icons24 = entry.get("icons24", ())
        icons48 = entry.get("icons48", ())
        grads48 = entry.get("grads48", ())
        counts = entry.get("counts", ())
        if icons24:
            payload[f"{theme}_icons24"] = np.stack(icons24, axis=0).astype(np.float32)
            payload[f"{theme}_icons48"] = np.stack(icons48, axis=0).astype(np.float32)
            payload[f"{theme}_grads48"] = np.stack(grads48, axis=0).astype(np.float32)
            payload[f"{theme}_counts"] = np.asarray(counts, dtype=np.int32)
        else:
            payload[f"{theme}_icons24"] = np.zeros((0, 24, 24, 3), dtype=np.float32)
            payload[f"{theme}_icons48"] = np.zeros((0, 48, 48, 3), dtype=np.float32)
            payload[f"{theme}_grads48"] = np.zeros((0, 48, 48), dtype=np.float32)
            payload[f"{theme}_counts"] = np.zeros((0,), dtype=np.int32)
    fd, tmp_name = tempfile.mkstemp(prefix=".atlas-", suffix=".npz", dir=str(atlas_path.parent))
    os.close(fd)
    try:
        np.savez_compressed(tmp_name, **payload)
        os.replace(tmp_name, atlas_path)
        _ATLAS_CACHE.update({"path": str(atlas_path), "mtime": os.path.getmtime(atlas_path), "data": _clone_atlas(data)})
    except OSError:
        try:
            os.unlink(tmp_name)
        except OSError:
            pass
        raise


def atlas_summary(path=None):
    data = load_atlas(path)
    return {
        "path": str(Path(path) if path is not None else Path(os.environ.get("TILE_ATLAS_PATH", str(DEFAULT_ATLAS_PATH)))),
        "green_kinds": len(data["green"]["icons24"]),
        "blue_kinds": len(data["blue"]["icons24"]),
        "total_kinds": len(data["green"]["icons24"]) + len(data["blue"]["icons24"]),
        "green_samples": int(sum(data["green"]["counts"])),
        "blue_samples": int(sum(data["blue"]["counts"])),
    }


def _icon_dist(a, b):
    return float(np.mean(np.abs(a - b)))


def merge_observations(atlas_data, theme, icons24, icons48=None, max_entries=32):
    """Merge observed bright tile icons into the theme atlas using EMA refinement.

    Returns (updated_count, added_count).
    """
    if theme not in ("green", "blue") or not icons24:
        return 0, 0
    entry = atlas_data.setdefault(theme, {"icons24": [], "icons48": [], "grads48": [], "counts": []})
    match_limit = 23.0 if theme == "blue" else 16.0
    new_icon_min_dist = 32.0 if theme == "blue" else 30.0
    updated = 0
    added = 0
    for i, ic24 in enumerate(icons24):
        ic24 = np.asarray(ic24, dtype=np.float32)
        if icons48 is not None and i < len(icons48) and icons48[i] is not None:
            ic48 = np.asarray(icons48[i], dtype=np.float32)
        else:
            ic48 = cv2.resize(ic24, (48, 48), interpolation=cv2.INTER_CUBIC)
        dists = sorted(((_icon_dist(ic24, proto), idx) for idx, proto in enumerate(entry["icons24"])))
        if dists and dists[0][0] < match_limit:
            # Skip ambiguous merges near the decision boundary.
            if len(dists) > 1 and dists[1][0] - dists[0][0] < 2.2:
                continue
            idx = dists[0][1]
            c = min(40, entry["counts"][idx])
            alpha = 1.0 / (c + 1.0)
            entry["icons24"][idx] = ((1.0 - alpha) * entry["icons24"][idx] + alpha * ic24).astype(np.float32)
            entry["icons48"][idx] = ((1.0 - alpha) * entry["icons48"][idx] + alpha * ic48).astype(np.float32)
            entry["grads48"][idx] = compute_grad48(entry["icons48"][idx])
            entry["counts"][idx] = entry["counts"][idx] + 1
            updated += 1
        elif len(entry["icons24"]) < max_entries and (not dists or dists[0][0] >= new_icon_min_dist):
            entry["icons24"].append(ic24.copy())
            entry["icons48"].append(ic48.copy())
            entry["grads48"].append(compute_grad48(ic48))
            entry["counts"].append(1)
            added += 1
    return updated, added


def prune_duplicates(atlas_data):
    """Remove near-duplicate clone icons while preserving high-count canonical prototypes."""
    removed = {}
    for theme in ("green", "blue"):
        entry = atlas_data.get(theme)
        if not entry or not entry.get("icons24"):
            removed[theme] = 0
            continue
        min_dist = 32.0 if theme == "blue" else 30.0
        order = sorted(range(len(entry["icons24"])), key=lambda i: (-int(entry["counts"][i]), i))
        kept = []
        for idx in order:
            ic = entry["icons24"][idx]
            if all(_icon_dist(ic, entry["icons24"][k]) >= min_dist for k in kept):
                kept.append(idx)
        kept.sort()
        removed[theme] = len(entry["icons24"]) - len(kept)
        if removed[theme] > 0:
            entry["icons24"] = [entry["icons24"][i] for i in kept]
            entry["icons48"] = [entry["icons48"][i] for i in kept]
            entry["grads48"] = [entry["grads48"][i] for i in kept]
            entry["counts"] = [entry["counts"][i] for i in kept]
    return removed


def build_highres_bank(prototypes24, theme_atlas=None):
    """Align 48x48 color and Sobel gradient templates with a 24x24 prototype list."""
    n = len(prototypes24)
    if n == 0:
        return np.zeros((0, 48, 48, 3), dtype=np.float32), np.zeros((0, 48, 48), dtype=np.float32)
    atlas24 = (theme_atlas or {}).get("icons24", ())
    atlas48 = (theme_atlas or {}).get("icons48", ())
    atlas_g = (theme_atlas or {}).get("grads48", ())
    protos48 = []
    grads48 = []
    for i, p24 in enumerate(prototypes24):
        p24_arr = np.asarray(p24, dtype=np.float32)
        if i < len(atlas48) and i < len(atlas24) and _icon_dist(p24_arr, atlas24[i]) < 6.0:
            protos48.append(atlas48[i])
            grads48.append(atlas_g[i])
        else:
            best_idx = -1
            best_d = 12.0
            for j, a24 in enumerate(atlas24):
                d = _icon_dist(p24_arr, a24)
                if d < best_d:
                    best_d = d
                    best_idx = j
            if best_idx >= 0:
                protos48.append(atlas48[best_idx])
                grads48.append(atlas_g[best_idx])
            else:
                p48 = cv2.resize(p24_arr, (48, 48), interpolation=cv2.INTER_CUBIC).astype(np.float32)
                protos48.append(p48)
                grads48.append(compute_grad48(p48))
    return np.stack(protos48, axis=0), np.stack(grads48, axis=0)


def bootstrap_from_frames(frame_paths, out_path=None):
    """Extract and cluster bright WeChat tiles across real screenshots into a persistent atlas."""
    import vision

    atlas_data = load_atlas(out_path) if (out_path and Path(out_path).exists()) else empty_atlas()
    frames_used = 0
    tiles_total = 0
    for raw_path in frame_paths:
        path = Path(raw_path)
        if not path.exists():
            continue
        frame = vision.load_frame(path)
        if frame is None:
            continue
        try:
            canonical, _ = vision.normalize_frame(frame)
            theme = vision._detect_theme(canonical)
            if theme not in ("green", "blue"):
                continue
            icons24 = []
            icons48 = []
            for _, _, icon24, icon48 in vision.components_highres(canonical, vision.BOARD, theme):
                icons24.append(icon24)
                icons48.append(icon48)
            for _, _, icon24, icon48 in vision.components_highres(canonical, vision.TRAY, theme, tray=True):
                icons24.append(icon24)
                icons48.append(icon48)
        except ValueError:
            continue
        if icons24:
            merge_observations(atlas_data, theme, icons24, icons48)
            frames_used += 1
            tiles_total += len(icons24)
    save_atlas(atlas_data, out_path)
    return {
        "frames_used": frames_used,
        "tiles_total": tiles_total,
        **atlas_summary(out_path),
    }


if __name__ == "__main__":
    import json
    import sys

    paths = sys.argv[1:]
    if not paths:
        work_dir = Path(__file__).resolve().parent.parent
        paths = sorted(
            str(p) for p in work_dir.rglob("*")
            if p.suffix.lower() in {".png", ".jpg", ".jpeg"} and "vision-tool" not in p.parts
        )
    print(json.dumps(bootstrap_from_frames(paths), ensure_ascii=False, indent=2))
