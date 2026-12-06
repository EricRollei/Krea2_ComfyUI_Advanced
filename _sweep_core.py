# Copyright (c) 2026 Eric Hiss. All rights reserved.
# Licensed under the terms in LICENSE.md.
"""
Sweep engine (package-agnostic)
===============================
Runs a plan of settings combos through a host generator, scores each result with
cheap technical metrics (CPU, milliseconds), writes metadata-stamped cell PNGs +
a labeled contact sheet + a JSON manifest, and survives interrupts/failures.

Deliberately knows NOTHING about Krea2 (or any package): the host supplies
callables. Porting to another node set (qwen, ...) = new plan node + adapter,
this file unchanged.

Host contract (all images are numpy float32 HxWx3 in 0..1):
    run_one(overrides: dict) -> np.ndarray          # generate one cell
        (or (np.ndarray, dict) - the dict is merged into that cell's
        manifest record, e.g. {"s1_reused": True})
    resolve_values(overrides: dict) -> dict         # full resolved recipe (manifest)
    settings_string(resolved: dict) -> str          # recipe JSON for the PNG chunk
Optional:
    interrupt_check() -> None (raises interrupt_exc) # called between cells
    interrupt_exc: BaseException subclass            # finalize-then-reraise
    progress(i, n) -> None
"""

from __future__ import annotations

import csv
import json
import math
import os
import re
import time
import traceback

import numpy as np

SWEEP_MANIFEST_VERSION = 1

METRIC_KEYS = ("sharpness_laplacian", "sharpness_tenengrad", "noise_sigma",
               "flat_chroma_var", "clip_fraction")
# Direction for "best-first" sorting per metric (True = higher is better).
METRIC_HIGHER_BETTER = {"sharpness_laplacian": True, "sharpness_tenengrad": True,
                        "noise_sigma": False, "flat_chroma_var": False,
                        "clip_fraction": False, "time_s": False,
                        "uniqueness": True, "uniq_ckpt": True}


# ── metrics (numpy only; no torch / skimage / model loads) ───────────────────

def _luma(img: np.ndarray) -> np.ndarray:
    return (0.2126 * img[..., 0] + 0.7152 * img[..., 1] + 0.0722 * img[..., 2])


def _conv3(x: np.ndarray, k: np.ndarray) -> np.ndarray:
    """3x3 valid convolution via shifted slices (fast enough, no scipy)."""
    h, w = x.shape
    out = np.zeros((h - 2, w - 2), dtype=np.float32)
    for dy in range(3):
        for dx in range(3):
            kv = k[dy, dx]
            if kv != 0.0:
                out += kv * x[dy:h - 2 + dy, dx:w - 2 + dx]
    return out


_LAP = np.array([[0, 1, 0], [1, -4, 1], [0, 1, 0]], dtype=np.float32)
_SOBX = np.array([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], dtype=np.float32)
_SOBY = _SOBX.T.copy()


def compute_metrics(img: np.ndarray) -> dict:
    """Technical-quality metrics on a float32 HxWx3 image in 0..1.

    sharpness_laplacian : variance of the Laplacian of luma (classic focus
                          measure; oversharpening halos inflate it).
    sharpness_tenengrad : mean squared Sobel gradient magnitude (rewards real
                          edge energy; less halo-sensitive than the Laplacian,
                          so the PAIR disagreeing flags oversharpening).
    noise_sigma         : robust noise std estimate from the finest Haar
                          diagonal band (median|HH|/0.6745) - texture-resistant.
    flat_chroma_var     : chroma variance restricted to low-gradient regions -
                          the splotch/residue detector (color mottle in what
                          should be flat areas).
    clip_fraction       : fraction of channel samples at 0/255 (blowout/crush).
    Metrics are computed on a <=1MP downsample-by-striding for speed EXCEPT the
    noise estimate, which uses the native-res crop center (decimation aliases
    noise). Values are comparable WITHIN a sweep (same content), not across
    prompts.
    """
    img = np.asarray(img, dtype=np.float32)
    h, w = img.shape[:2]
    # noise on native pixels (center crop up to 1024^2 for speed)
    ch, cw = min(h, 1024), min(w, 1024)
    y0, x0 = (h - ch) // 2, (w - cw) // 2
    ly_n = _luma(img[y0:y0 + ch, x0:x0 + cw]) * 255.0
    d = (ly_n[0::2, 0::2][:ch // 2, :cw // 2] - ly_n[0::2, 1::2][:ch // 2, :cw // 2]
         - ly_n[1::2, 0::2][:ch // 2, :cw // 2] + ly_n[1::2, 1::2][:ch // 2, :cw // 2]) * 0.5
    noise_sigma = float(np.median(np.abs(d)) / 0.6745)

    stride = max(1, int(math.ceil(math.sqrt((h * w) / 1_048_576))))
    s = img[::stride, ::stride]
    ly = _luma(s) * 255.0
    lap = _conv3(ly, _LAP)
    gx, gy = _conv3(ly, _SOBX), _conv3(ly, _SOBY)
    gm = gx * gx + gy * gy
    sharp_lap = float(lap.var())
    sharp_ten = float(gm.mean())

    thr = np.percentile(gm, 25.0)
    flat = gm <= thr
    chroma = (s.max(axis=-1) - s.min(axis=-1))[1:-1, 1:-1] * 255.0
    flat_chroma_var = float(chroma[flat].var()) if flat.any() else 0.0

    u8 = np.clip(img * 255.0 + 0.5, 0, 255).astype(np.uint8)
    clip_fraction = float(((u8 <= 1) | (u8 >= 254)).mean())

    return {"sharpness_laplacian": round(sharp_lap, 2),
            "sharpness_tenengrad": round(sharp_ten, 2),
            "noise_sigma": round(noise_sigma, 3),
            "flat_chroma_var": round(flat_chroma_var, 2),
            "clip_fraction": round(clip_fraction, 5)}


# ── grid expansion (generic helper for plan nodes) ───────────────────────────

def expand_grid(axes: dict) -> list:
    """Cartesian product of {axis_name: [ {override-dict}, ... ]} entries.
    Each axis value is already a partial override dict (the plan node does the
    key mapping); axes with an empty list are skipped. Returns merged dicts in
    a stable (first axis slowest) order."""
    combos = [dict()]
    for name, values in axes.items():
        if not values:
            continue
        combos = [dict(c, **v) for c in combos for v in values]
    return combos


def short_label(overrides: dict) -> str:
    """Contact-sheet caption: stage-grouped shorthand, one line per stage.

    Eric's spec (2026-07-29): 's1: 2.5mp res_2m+beta57 h7' style - sampler and
    schedule joined with '+', compact unit suffixes, stages without swept keys
    omitted, non-stage keys on their own trailing line."""
    st_tok = {"s1": {}, "s2": {}, "s3": {}}
    rest = []
    for k in sorted(overrides.keys()):
        if str(k).startswith("_") and k != "_seed":
            continue
        if k == "checkpoint":      # shown in the sheet's header band instead (2026-11-08)
            continue
        v = overrides[k]
        vs = f"{v:g}" if isinstance(v, float) else str(v)
        st = k[:2] if k[:3] in ("s1_", "s2_", "s3_") else None
        if st:
            st_tok[st][k[3:]] = vs
        elif k == "_seed":
            rest.append(f"seed {vs}")
        elif k == "sigma_profile":
            rest.append(f"\u2605{vs}")
        elif k == "lora_stack":       # stacks mode: 'a @0.8 | b @0.6' -> 'a @0.8 + b @0.6'
            rest.append(vs.replace(" | ", " + "))
        elif k == "churn_form":
            rest.append(vs)
        elif k == "trigger_join":                       # temporary test axis (2026-10-29)
            rest.append("join " + vs)
        elif k == "lora_mult":
            rest.append("x" + vs)
        elif k == "prompt":
            rest.append("prompt: " + (vs[:34] + "\u2026" if len(vs) > 35 else vs))
        else:
            rest.append(f"{k}={vs}")
    lines = []
    for st in ("s1", "s2", "s3"):
        t = st_tok[st]
        if not t:
            continue
        bits = []
        if "megapixels" in t:
            bits.append(t.pop("megapixels") + "mp")
        sam, sch = t.pop("sampler", None), t.pop("schedule", None)
        if sam or sch:
            bits.append("+".join(x for x in (sam, sch) if x))
        if "steps" in t:
            bits.append(t.pop("steps") + "st")
        if "start_step" in t or "end_step" in t:
            bits.append(f"w{t.pop('start_step', '?')}-{t.pop('end_step', '?')}")
        if "hybrid_steps" in t:
            bits.append("h" + t.pop("hybrid_steps"))
        if "hybrid_handoff" in t:
            bits.append("hs" + t.pop("hybrid_handoff"))
        if "sde_hi" in t or "sde_lo" in t:
            bits.append(f"b{t.pop('sde_hi', '1')}-{t.pop('sde_lo', '0')}")
        if "eta" in t:
            bits.append("e" + t.pop("eta"))
        if "cfg" in t:
            bits.append("cfg" + t.pop("cfg"))
        if "noise" in t:
            bits.append(t.pop("noise"))
        for k2, v2 in t.items():
            bits.append(f"{k2}={v2}")
        lines.append(f"{st}: " + " ".join(bits))
    if rest:
        lines.append("  ".join(rest))
    return chr(10).join(lines) if lines else "(base)"


def diff_label(overrides: dict) -> str:
    """Human caption for a cell: the swept keys only, compactly."""
    parts = []
    for k in sorted(overrides.keys()):
        if k.startswith("_"):
            continue
        v = overrides[k]
        if isinstance(v, float):
            v = f"{v:g}"
        parts.append(f"{k}={v}")
    return "  ".join(parts) if parts else "(base)"


# ── contact sheet ────────────────────────────────────────────────────────────

def _load_font(px: int):
    from PIL import ImageFont
    for name in ("arial.ttf", "seguisb.ttf", "DejaVuSans.ttf"):
        try:
            return ImageFont.truetype(name, px)
        except Exception:
            continue
    return ImageFont.load_default()


def _wrap(text: str, draw, font, max_w: int) -> list:
    words, lines, cur = text.split(), [], ""
    for wd in words:
        t = (cur + " " + wd).strip()
        if draw.textlength(t, font=font) <= max_w or not cur:
            cur = t
        else:
            lines.append(cur)
            cur = wd
    if cur:
        lines.append(cur)
    return lines[:5]


def render_contact_sheet(cells: list, tile_px: int, header: str) -> np.ndarray:
    """cells: [{image: np HxWx3 float 0..1 | None, caption: str, note: str}].
    Returns the sheet as float32 HxWx3 in 0..1."""
    from PIL import Image, ImageDraw
    n = max(1, len(cells))
    cols = int(math.ceil(math.sqrt(n)))
    rows = int(math.ceil(n / cols))
    font = _load_font(max(14, tile_px // 24))
    hfont = _load_font(max(16, tile_px // 20))
    probe = ImageDraw.Draw(Image.new("RGB", (8, 8)))
    lh = max(17, tile_px // 20)

    tiles = []
    for c in cells:
        im = c.get("image")
        if im is None:
            t = Image.new("RGB", (tile_px, int(tile_px * 0.6)), (40, 24, 24))
            d = ImageDraw.Draw(t)
            for i, ln in enumerate(_wrap("FAILED: " + c.get("note", ""), probe, font, tile_px - 12)):
                d.text((6, 6 + i * lh), ln, fill=(255, 120, 120), font=font)
        else:
            u8 = np.clip(np.asarray(im, dtype=np.float32) * 255.0 + 0.5, 0, 255).astype(np.uint8)
            t = Image.fromarray(u8)
            t.thumbnail((tile_px, tile_px * 4), Image.LANCZOS)
        cap_lines = []
        for para in str(c.get("caption", "")).split(chr(10)):
            cap_lines += _wrap(para, probe, font, tile_px - 8)
        note_lines = _wrap(c.get("note", ""), probe, font, tile_px - 8)
        tiles.append((t, cap_lines, note_lines))

    cap_h = max(len(cl) + len(nl) for _, cl, nl in tiles) * lh + 10
    tile_h = max(t.height for t, _, _ in tiles)
    head_h = lh + 14
    W = cols * (tile_px + 8) + 8
    H = head_h + rows * (tile_h + cap_h + 8) + 8
    sheet = Image.new("RGB", (W, H), (16, 16, 18))
    d = ImageDraw.Draw(sheet)
    d.text((8, 6), header, fill=(230, 230, 230), font=hfont)
    for i, (t, cap_lines, note_lines) in enumerate(tiles):
        r, cc = divmod(i, cols)
        x = 8 + cc * (tile_px + 8) + (tile_px - t.width) // 2
        y = head_h + 8 + r * (tile_h + cap_h + 8)
        sheet.paste(t, (x, y))
        ty = y + tile_h + 4
        tx = 8 + cc * (tile_px + 8)
        for j, ln in enumerate(cap_lines):
            d.text((tx + 2, ty + j * lh), ln, fill=(210, 210, 210), font=font)
        for nn, note in enumerate(note_lines):
            d.text((tx + 2, ty + (len(cap_lines) + nn) * lh), note,
                   fill=(150, 200, 150), font=font)
    return np.asarray(sheet, dtype=np.float32) / 255.0


# ── main loop ────────────────────────────────────────────────────────────────

def _slug(s: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", str(s)).strip("_")[:48] or "model"


def _ckpt_short(name) -> str:
    """'krea2\\darkBeast_v3.safetensors' -> 'darkBeast_v3' (checkpoint sweeps, 2026-11-08)."""
    return os.path.splitext(os.path.basename(str(name or "").replace("\\", "/")))[0]


def _fname_tag(overrides: dict) -> str:
    """Compact value-only tag for cell filenames: '_deis_3m_beta57_10'.
    Keys are dropped (they repeat per sweep); values keep sorted-key order so
    filenames align with captions/manifest. Capped for filesystem sanity."""
    vals = [f"{v:g}" if isinstance(v, float) else str(v)
            for k, v in sorted(overrides.items())
            if not str(k).startswith("_") and k != "checkpoint"]
    if overrides.get("checkpoint"):   # checkpoint sweeps (2026-11-08): short checkpoint name first
        vals.insert(0, _ckpt_short(overrides["checkpoint"])[:20])
    tag = _slug("_".join(vals))[:48].rstrip("_.")
    return f"_{tag}" if tag else ""


def run_sweep(plan: dict, *, run_one, resolve_values, settings_string,
              out_root: str, checkpoint_name: str, base_seed: int,
              interrupt_check=None, interrupt_exc=None, progress=None,
              log=print) -> dict:
    """Execute the plan. Returns
        {cells, results, sheet, manifest_path, sweep_dir, incomplete}
    where cells is aligned with results (None image for failed cells).
    On interrupt: files + manifest are finalized (incomplete=True), then the
    interrupt is re-raised so the queue stops normally - disk artifacts survive."""
    combos = list(plan.get("combos", []))
    labels = plan.get("labels") or [diff_label(c) for c in combos]
    n = len(combos)
    try:
        from . import _sweep_files as _sf
    except ImportError:
        import _sweep_files as _sf
    # the sweep's name (preset / custom / '<preset>-edited') in the folder and file names (2026-10-15)
    sweep_name = _sf.sweep_name(plan.get("meta") or {})
    files = _sf.file_names(sweep_name)
    sweep_id = time.strftime("%Y%m%d_%H%M%S") + "_" + sweep_name + "_" + _slug(checkpoint_name)
    sweep_dir = os.path.join(out_root, sweep_id)
    os.makedirs(sweep_dir, exist_ok=True)

    quick = bool(plan.get("quick_screen"))
    screen_mp = float(plan.get("screen_megapixels", 1.0))
    seeds = plan.get("seeds") or []
    score = bool(plan.get("score_metrics", True))

    results, cells, incomplete = [], [], False
    interrupted = None
    t_sweep = time.time()
    for i, (ov, lab) in enumerate(zip(combos, labels)):
        if interrupt_check is not None:
            try:
                interrupt_check()
            except BaseException as e:  # finalize below, then re-raise
                interrupted, incomplete = e, True
                log(f"[sweep] interrupted before cell {i}/{n}; finalizing partial results")
                break
        eff = dict(ov)
        if quick:
            eff["upscale_to_stage2"] = 0.0
            eff["upscale_to_stage3"] = 0.0
            if "s1_megapixels" not in ov:  # a swept megapixels axis wins
                eff["s1_megapixels"] = screen_mp
        seed = int(seeds[i]) if i < len(seeds) else int(base_seed)
        # 2026-10-25: a cell that carries its own seed (seeds axis OR a hand-written combos line)
        # always gets it - never passed through to the engine as an unknown "_seed" kwarg.
        if "_seed" in ov:
            seed = int(eff.pop("_seed"))
        eff.pop("_coerced_noise", None)
        eff["seed"] = seed
        coerced = bool(ov.get("_coerced_noise"))
        log(f"[sweep {i + 1}/{n}] {lab}" + ("  (noise->white for lcm)" if coerced else ""))
        if progress is not None:
            progress(i, n)
        rec = {"index": i, "overrides": {k: v for k, v in ov.items() if not k.startswith('_')},
               "label": lab, "seed": seed, "coerced_noise_white": coerced,
               "quick_screen": quick}
        t0 = time.time()
        try:
            img = run_one(eff)
            if isinstance(img, tuple):
                img, _extra = img
                if isinstance(_extra, dict):
                    rec.update(_extra)
            img = np.asarray(img, dtype=np.float32)
            rec["time_s"] = round(time.time() - t0, 2)
            rec["resolved"] = resolve_values(eff)
            if score:
                rec["metrics"] = compute_metrics(img)
            fname = f"cell_{i:03d}{_fname_tag(rec['overrides'])}.png"
            _save_png(os.path.join(sweep_dir, fname), img,
                      settings_string(rec["resolved"]), json.dumps(rec["overrides"]))
            rec["file"] = fname
            cells.append(img)
        except BaseException as e:
            if interrupt_exc is not None and isinstance(e, interrupt_exc):
                interrupted, incomplete = e, True
                rec["error"] = "interrupted mid-cell"
                results.append(rec)
                cells.append(None)
                log(f"[sweep] interrupted during cell {i}; finalizing partial results")
                break
            rec["time_s"] = round(time.time() - t0, 2)
            rec["error"] = f"{type(e).__name__}: {e}"
            log(f"[sweep {i + 1}/{n}] FAILED: {rec['error']}")
            traceback.print_exc()
            cells.append(None)
        results.append(rec)

    # Composition uniqueness (model-free): mean absolute difference between
    # cells' 64x64 luma thumbnails, grouped per prompt block (cross-prompt
    # distances are meaningless - different prompts differ by construction).
    # With the sweep's fixed seed, this distance IS composition divergence.
    # Fixed-size thumbs keep mixed-resolution cells (megapixels axis)
    # comparable. Score is 0-100-ish; higher = more unlike its group.
    ok_idx = [j for j, r in enumerate(results)
              if "error" not in r and j < len(cells) and cells[j] is not None]
    if len(ok_idx) >= 2:
        thumbs = {}
        for j in ok_idx:
            im = cells[j]
            h, w0 = im.shape[:2]
            ys = (np.linspace(0, h - 1, 64)).astype(int)
            xs = (np.linspace(0, w0 - 1, 64)).astype(int)
            thumbs[j] = _luma(im[ys][:, xs])
        u_groups = {}
        for j in ok_idx:
            _ov = results[j].get("overrides", {})
            # group per (prompt, S1 megapixels): cross-resolution distance is a
            # resolution artifact, not composition divergence - and per-MP
            # grouping makes seed-variance-vs-resolution protocols readable.
            u_groups.setdefault((str(_ov.get("checkpoint", "")), str(_ov.get("prompt", "")),
                                 str(_ov.get("s1_megapixels", ""))), []).append(j)
        for grp in u_groups.values():
            for j in grp:
                others = [k for k in grp if k != j]
                if not others:
                    continue
                d = float(np.mean([np.mean(np.abs(thumbs[j] - thumbs[k]))
                                   for k in others]))
                results[j].setdefault("metrics", {})["uniqueness"] = round(d * 100.0, 2)
        # Checkpoint sweeps (2026-11-08): 'uniqueness' above is within each checkpoint. uniq_ckpt
        # compares each cell with the SAME cell (same settings and seed) on the other checkpoints -
        # high = this checkpoint renders that setting most differently from the rest.
        if len({str(results[j].get("overrides", {}).get("checkpoint", "")) for j in ok_idx}) >= 2:
            x_groups = {}
            for j in ok_idx:
                _ov = {k: v for k, v in results[j].get("overrides", {}).items() if k != "checkpoint"}
                x_groups.setdefault((json.dumps(_ov, sort_keys=True, default=str),
                                     results[j].get("seed")), []).append(j)
            for grp in x_groups.values():
                for j in grp:
                    others = [k for k in grp if k != j]
                    if not others:
                        continue
                    d = float(np.mean([np.mean(np.abs(thumbs[j] - thumbs[k])) for k in others]))
                    results[j].setdefault("metrics", {})["uniq_ckpt"] = round(d * 100.0, 2)

    # order for the sheet
    sort_by = plan.get("sort_by", "plan_order")
    order = list(range(len(results)))
    if sort_by != "plan_order" and results:
        hb = METRIC_HIGHER_BETTER.get(sort_by, True)

        def keyf(j):
            r = results[j]
            v = r.get("metrics", {}).get(sort_by, r.get(sort_by))
            if v is None:
                return math.inf
            return -v if hb else v
        order = sorted(order, key=keyf)

    sheet_cells = []
    for j in order:
        r = results[j]
        note = ""
        if "metrics" in r:
            # Shorthand (Eric 2026-07-29): T time, S sharp_ten (the more
            # trustworthy of the two sharpness numbers), C clip% with !/!!
            # at his field-calibrated 4%/6% suspect/bad thresholds, N noise,
            # U uniqueness (in a fixed-seed settings sweep LOW = consensus,
            # HIGH = outlier/broken; high is only "better" in seed sweeps).
            # splotch dropped from the sheet (no discrimination) - CSV keeps it.
            m = r["metrics"]
            clip_pct = 100.0 * m.get("clip_fraction", 0.0)
            cflag = "!!" if clip_pct > 6.0 else ("!" if clip_pct > 4.0 else "")
            note = (f"T{r.get('time_s', 0):.0f}s  "
                    f"S{m['sharpness_tenengrad'] / 1000.0:.1f}k  "
                    f"C{clip_pct:.1f}%{cflag}  N{m['noise_sigma']:.1f}")
            if "uniqueness" in m:
                note += f"  U{m['uniqueness']:.0f}"
            if "uniq_ckpt" in m:               # vs the same cell on the other checkpoints
                note += f"  X{m['uniq_ckpt']:.0f}"
        elif "time_s" in r:
            note = f"{r['time_s']:.1f}s"
        sheet_cells.append({"image": cells[j] if j < len(cells) else None,
                            "caption": f"#{r['index']}  " + short_label(r.get("overrides", {})),
                            "note": note or r.get("error", "")})
    header = (f"{sweep_id}   {len([r for r in results if 'file' in r])}/{n} cells   "
              f"sort: {sort_by}" + ("   QUICK-SCREEN" if quick else "")
              + ("   INCOMPLETE" if incomplete else ""))
    tile = int(plan.get("tile_px", 448))
    # Checkpoint sweeps (2026-11-08): one sheet per checkpoint (contact_sheet_<name>.png), and the
    # main contact_sheet.png = those blocks stacked, each under its own header band.
    ck_seq = []
    for j in order:
        _n = str(results[j].get("overrides", {}).get("checkpoint", ""))
        if _n not in ck_seq:
            ck_seq.append(_n)
    if sheet_cells and len([c for c in ck_seq if c]) >= 1 and len(ck_seq) >= 2:
        blocks = []
        for _n in ck_seq:
            sub = [sc for sc, j in zip(sheet_cells, order)
                   if str(results[j].get("overrides", {}).get("checkpoint", "")) == _n]
            nm = _ckpt_short(_n) if _n else "loaded checkpoint"
            ok_n = len([1 for j in order if str(results[j].get("overrides", {}).get("checkpoint", "")) == _n
                        and "file" in results[j]])
            b = render_contact_sheet(sub, tile, f"{nm}   {ok_n}/{len(sub)} cells   {sweep_id}"
                                     + ("   QUICK-SCREEN" if quick else ""))
            _save_png(os.path.join(sweep_dir, f"contact_sheet_{_slug(nm)}.png"), b, None, None)
            blocks.append(b)
        W = max(b.shape[1] for b in blocks)
        parts = []
        for b in blocks:
            if b.shape[1] < W:
                b = np.concatenate([b, np.zeros((b.shape[0], W - b.shape[1], b.shape[2]), b.dtype)], axis=1)
            parts.append(b)
            parts.append(np.zeros((16, W, b.shape[2]), b.dtype))
        sheet = np.concatenate(parts[:-1], axis=0)
    else:
        sheet = render_contact_sheet(sheet_cells, tile, header) \
            if sheet_cells else np.zeros((64, 64, 3), np.float32)
    _save_png(os.path.join(sweep_dir, "contact_sheet.png"), sheet, None, None)

    manifest = {"sweep_manifest_version": SWEEP_MANIFEST_VERSION,
                "sweep_id": sweep_id, "created": time.strftime("%Y-%m-%d %H:%M:%S"),
                "checkpoint": checkpoint_name, "incomplete": incomplete,
                "total_s": round(time.time() - t_sweep, 1),
                # what was run and why (2026-10-15): sweep_preset, preset_notes, run_notes from the SweepPlan node
                "about": dict(plan.get("meta") or {}),
                "sweep_name": sweep_name, "files": files,
                "plan": {k: v for k, v in plan.items() if k != "combos"},
                "n_planned": n, "sort_by": sort_by, "order": order,
                "base": resolve_values({}), "cells": results}
    manifest_path = os.path.join(sweep_dir, files["manifest"])
    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2, ensure_ascii=False)
    # Human-readable summary table (opens straight into a spreadsheet). One row
    # per cell: what varied, per-cell generation time, rounded scores.
    swept_cols = sorted({k for r in results for k in r.get("overrides", {})})
    # the LoRAs each cell actually ran (host-supplied 'loras'), swept or not (2026-10-15)
    lora_col = ["loras"] if any(r.get("loras") for r in results) else []
    # trajectory-probe summaries (2026-10-22): any scalar host field named probe_*
    probe_cols = sorted({k for r in results for k, v in r.items()
                         if str(k).startswith("probe_") and isinstance(v, (int, float))})
    with open(os.path.join(sweep_dir, files["summary"]), "w", newline="",
              encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["cell", "file", "gen_time_s"] + swept_cols + lora_col + probe_cols
                   + ["sharp_lap", "sharp_ten", "noise", "splotch", "clip_pct",
                      "uniqueness", "uniq_ckpt", "s1_reused", "negpip", "profile", "error"])
        for r in results:
            m = r.get("metrics") or {}
            w.writerow([r["index"], r.get("file", ""), r.get("time_s", "")]
                       + [r.get("overrides", {}).get(k, "") for k in swept_cols]
                       + [" | ".join(str(r.get("loras") or "").splitlines()) for _c in lora_col]
                       + [r.get(k, "") for k in probe_cols]
                       + [round(m["sharpness_laplacian"]) if m else "",
                          round(m["sharpness_tenengrad"]) if m else "",
                          round(m.get("noise_sigma", 0), 1) if m else "",
                          round(m.get("flat_chroma_var", 0)) if m else "",
                          round(100 * m.get("clip_fraction", 0), 2) if m else "",
                          m.get("uniqueness", ""), m.get("uniq_ckpt", ""),
                          r.get("s1_reused", ""), r.get("negpip", ""), r.get("profile", ""), r.get("error", "")])
    # sweep_info.txt + sweep_review.xlsx (2026-10-15); never fails the sweep
    try:
        try:
            from ._sweep_review import write_all as _write_extras
        except ImportError:
            from _sweep_review import write_all as _write_extras
        _write_extras(sweep_dir, manifest, log=log)
    except Exception as _e:
        log(f"[sweep] sweep_info / review not written: {_e}")
    log(f"[sweep] {sweep_dir}: {len([r for r in results if 'file' in r])}/{n} ok, "
        f"{files['manifest']}, contact sheet, {files['info']} and {files['review']} written "
        f"({manifest['total_s']}s)")
    if interrupted is not None:
        raise interrupted
    return {"cells": cells, "results": results, "sheet": sheet,
            "manifest_path": manifest_path, "sweep_dir": sweep_dir,
            "incomplete": incomplete}


def _save_png(path: str, img: np.ndarray, settings_str, overrides_json):
    from PIL import Image
    from PIL.PngImagePlugin import PngInfo
    u8 = np.clip(np.asarray(img, dtype=np.float32) * 255.0 + 0.5, 0, 255).astype(np.uint8)
    meta = PngInfo()
    if settings_str:
        meta.add_text("krea2_settings", settings_str)  # readable by Settings From Image
    if overrides_json:
        meta.add_text("sweep_cell", overrides_json)
    Image.fromarray(u8).save(path, pnginfo=meta)
