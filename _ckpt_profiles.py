# Copyright (c) 2026 Eric Hiss. All rights reserved.
# Licensed under the terms in LICENSE.md.
"""
Checkpoint profiles (2026-11-18, spec docs/spec_checkpoint_profiles_2026-11-12.md).

checkpoint_profiles.json (the user's own file, next to the other preset files) stores what each Krea 2 checkpoint likes:

    {"Krea2\\2949523-godago\\...\\godago_v20.safetensors": {
        "general":      {"s1_sampler": "lcm_hybrid2", "s1_steps": 12, "mu_s1": {"2": 1.45, "3": 1.7}},
        "realistic":    {"mu_s1": {"2": 1.55, "3": 1.65, "5": 2.25}, "mu_refine": {"4.5": 2.1}},
        "illustration": {"s1_eta": 0.0},
        "notes": "..."}}

A style is layered over "general". Any Ultra widget key may be stored, plus "sigma_profile" (a saved sigma curve)
and the mu tables: megapixels -> shift mu, measured values. Precedence when applied: a swept field > the profile >
the panel. mu tables: the measured value at a measured size; straight lines between measured sizes; beyond them the
best-fit trend of all the points (one point: the resolution rule's slope).
"""
import json
import os
from typing import Any, Dict, List, Optional, Tuple

STYLES = ("general", "realistic", "illustration")
FILE = os.path.join(os.path.dirname(__file__), "checkpoint_profiles.json")
MU_KEYS = ("mu_s1", "mu_refine")
SHIFT_KEYS = {"distilled_shift", "shift_mu_s1", "shift_mu_s2", "shift_mu_s3"}
RULE_SLOPE_PER_MP = 0.65 / 6144 * 1e6 / 256      # the resolution rule: d(mu)/d(MP) = 0.413
RULE_FLAT_MP = 6400 * 256 / 1e6                  # 1.6384 MP: the rule keeps 1.15 up to here


def load() -> Dict[str, Any]:
    try:
        with open(FILE, encoding="utf-8") as handle:
            data = json.load(handle)
        return data if isinstance(data, dict) else {}
    except (OSError, ValueError):
        return {}


def save_all(data: Dict[str, Any]) -> None:
    tmp = FILE + ".tmp"
    with open(tmp, "w", encoding="utf-8") as handle:
        json.dump(data, handle, indent=2, ensure_ascii=False)
    os.replace(tmp, FILE)


def _norm(name: str) -> str:
    return str(name or "").replace("\\", "/").strip().lower()


def checkpoint_name(path_or_name: str) -> str:
    """A full transformer path -> its name under models/diffusion_models (as the loader's dropdown shows it)."""
    p = str(path_or_name or "")
    if not p:
        return ""
    if os.path.isabs(p):
        try:
            import folder_paths
            for root in folder_paths.get_folder_paths("diffusion_models"):
                rp = os.path.abspath(root)
                if os.path.normcase(os.path.abspath(p)).startswith(os.path.normcase(rp) + os.sep):
                    return os.path.relpath(p, rp)
        except Exception:
            pass
    return p


def pipeline_checkpoint(pipe: Dict[str, Any]) -> str:
    tp = (pipe or {}).get("transformer_path") or ""
    if not tp:
        try:
            tp = (json.loads((pipe or {}).get("loader_settings") or "{}").get("loader") or {}).get("transformer_path") or ""
        except ValueError:
            tp = ""
    if not tp:
        base = (pipe or {}).get("base_pipeline_path") or ""
        return os.path.basename(str(base).rstrip("\\/"))
    return checkpoint_name(tp)


def find(data: Dict[str, Any], name: str) -> Tuple[Optional[str], Optional[Dict[str, Any]]]:
    n = _norm(name)
    for key, entry in data.items():
        if _norm(key) == n:
            return key, entry
    base = os.path.basename(n)
    hits = [(k, e) for k, e in data.items() if os.path.basename(_norm(k)) == base]
    return hits[0] if len(hits) == 1 else (None, None)


def resolve(name: str, style: str = "general") -> Dict[str, Any]:
    """{'found', 'key', 'fields', 'mu_s1', 'mu_refine', 'notes', 'style'} - style layered over general."""
    key, entry = find(load(), name)
    out = {"found": bool(entry), "key": key, "fields": {}, "mu_s1": {}, "mu_refine": {}, "notes": "",
           "style": style if style in STYLES else "general"}
    if not entry:
        return out
    layers = [entry.get("general") or {}]
    if out["style"] != "general":
        layers.append(entry.get(out["style"]) or {})
    for layer in layers:
        for k, v in layer.items():
            if k in MU_KEYS:
                out[k] = {str(a): float(b) for a, b in (v or {}).items()}
            else:
                out["fields"][k] = v
    out["notes"] = str(entry.get("notes") or "")
    return out


def mu_at(table: Dict[str, float], mp: float) -> Optional[float]:
    """Measured value at a measured size; straight lines between; beyond, the best-fit trend of all points."""
    pts = sorted((float(a), float(b)) for a, b in (table or {}).items())
    if not pts:
        return None
    if len(pts) == 1:
        x0, y0 = pts[0]
        return y0 + RULE_SLOPE_PER_MP * (max(mp, RULE_FLAT_MP) - max(x0, RULE_FLAT_MP))
    for (x0, y0), (x1, y1) in zip(pts, pts[1:]):
        if x0 <= mp <= x1:
            return y0 + (y1 - y0) * (mp - x0) / (x1 - x0) if x1 > x0 else y0
    n = len(pts)
    mx = sum(x for x, _ in pts) / n
    my = sum(y for _, y in pts) / n
    sxx = sum((x - mx) ** 2 for x, _ in pts)
    slope = sum((x - mx) * (y - my) for x, y in pts) / sxx if sxx else RULE_SLOPE_PER_MP
    x_end, y_end = (pts[0] if mp < pts[0][0] else pts[-1])
    return y_end + slope * (mp - x_end)


def apply(kwargs: Dict[str, Any], valid_keys, locked=()) -> Dict[str, Any]:
    """Apply the profile of the pipeline's checkpoint to kwargs (panel values) in place. `locked` = keys a sweep cell
    sets (they win). Returns a record: checkpoint, style, applied, overridden_by_sweep, mu tables (or None)."""
    pipe = kwargs.get("krea2_pipeline") or {}
    policy = pipe.get("_ckpt_profile") if isinstance(pipe, dict) else None
    if not policy or not policy.get("enabled", True):
        return {}
    name = pipeline_checkpoint(pipe)
    prof = resolve(name, policy.get("style", "general"))
    rec = {"checkpoint": name, "style": prof["style"], "found": prof["found"], "applied": [],
           "overridden_by_sweep": [], "tables": None}
    if not prof["found"]:
        print(f"[EricKrea2-Profile] no profile for {name} - panel settings")
        return rec
    locked = set(locked or ())
    valid = set(valid_keys or ()) | {"sigma_profile"}
    for k, v in prof["fields"].items():
        if k in locked:
            rec["overridden_by_sweep"].append(k)
        elif k in valid:
            kwargs[k] = v
            rec["applied"].append(k)
    if prof["mu_s1"] or prof["mu_refine"]:
        if locked & SHIFT_KEYS:
            rec["overridden_by_sweep"].append("mu tables")
        else:
            rec["tables"] = {"s1": prof["mu_s1"], "refine": prof["mu_refine"]}
            rec["applied"].append("mu tables")
    print(f"[EricKrea2-Profile] {name} ({prof['style']}): applied {', '.join(rec['applied']) or 'nothing'}"
          + (f"; swept over: {', '.join(rec['overridden_by_sweep'])}" if rec["overridden_by_sweep"] else ""))
    return rec


def save(name: str, style: str, fields: Dict[str, Any], mu_s1=None, mu_refine=None, notes=None) -> Dict[str, Any]:
    if style not in STYLES:
        return {"ok": False, "error": f"style must be one of {STYLES}"}
    data = load()
    key, entry = find(data, name)
    key = key or name
    entry = entry or {}
    layer = dict(fields or {})
    if mu_s1:
        layer["mu_s1"] = {str(k): float(v) for k, v in mu_s1.items()}
    if mu_refine:
        layer["mu_refine"] = {str(k): float(v) for k, v in mu_refine.items()}
    entry[style] = layer
    if notes is not None:
        entry["notes"] = str(notes)
    data[key] = entry
    save_all(data)
    return {"ok": True, "key": key, "style": style, "fields": len(layer)}


NOT_PROFILE_KEYS = {"prompt", "negative_prompt", "seed", "_seed", "checkpoint", "lora_stack", "lora_file", "lora_strength",
                    "lora_mult", "lora_baseline", "lora_target", "trigger_join", "width", "height", "aspect_ratio",
                    "s1_megapixels", "crop_bottom", "crop_overgen"} | SHIFT_KEYS


def add_to_profile(name: str, style: str, fields: Dict[str, Any], mu_s1_point=None, mu_refine_point=None,
                   note: str = "") -> Dict[str, Any]:
    """Promote (2026-11-18): merge fields into the style layer (existing ones kept unless replaced) and ADD measured
    mu points (mp, mu) to its tables - promoting cells of a mu sweep one by one builds the table."""
    if style not in STYLES:
        return {"ok": False, "error": f"style must be one of {STYLES}"}
    data = load()
    key, entry = find(data, name)
    key, entry = key or name, entry or {}
    layer = dict(entry.get(style) or {})
    layer.update({k: v for k, v in (fields or {}).items() if k not in NOT_PROFILE_KEYS and not str(k).startswith("_")})
    for tkey, point in (("mu_s1", mu_s1_point), ("mu_refine", mu_refine_point)):
        if point:
            table = dict(layer.get(tkey) or {})
            table[f"{round(float(point[0]), 2):g}"] = round(float(point[1]), 3)
            layer[tkey] = table
    entry[style] = layer
    if note:
        entry["notes"] = (str(entry.get("notes") or "") + ("\n" if entry.get("notes") else "") + note).strip()
    data[key] = entry
    save_all(data)
    return {"ok": True, "key": key, "style": style, "layer": layer}


# -- the fine-tuner's own recommendation, from the Civitai page (2026-11-18) -------------------------------------------
KEYWORDS = ("sampler", "scheduler", "schedule", "steps", "cfg", "shift", "denoise", "euler", "res_2", "res_3", "lcm",
            "karras", "beta", "simple", "dpm", "uni_pc", "deis", "er_sde", "guidance", "recommended", "settings")
CIVITAI_CACHE = os.path.join(os.path.dirname(__file__), "_ckpt_civitai_cache.json")


def civitai_recipe(name: str) -> Dict[str, Any]:
    """The lines of the checkpoint's Civitai model / version description that talk about samplers, schedulers, steps,
    cfg or shift - shown in the Save Profile dialog as a starting point. The version id comes from the file's folder
    names ({versionId}-Name / {versionId}_file). Cached; never raises."""
    import re
    parts = [x for x in str(name or "").replace("\\", "/").split("/") if x]
    # {modelId}-Name / {versionId}-Version / {versionId}_file_{fileId}: the version id is the file name's leading
    # number, else the deepest folder's leading number (a trailing number is a file id, not the version)
    lead = [m.group(1) for m in (re.match(r"(\d{6,})[-_]", x) for x in parts) if m]
    if not lead:
        return {"ok": False, "error": "no Civitai version id in the checkpoint's folder or file name"}
    vid = lead[-1]
    try:
        cache = json.load(open(CIVITAI_CACHE, encoding="utf-8"))
    except (OSError, ValueError):
        cache = {}
    if vid in cache:
        return cache[vid]
    import html
    import requests
    out = {"ok": False, "error": "Civitai did not answer", "version_id": vid}
    for host in ("https://civitai.com", "https://civitai.red"):
        try:
            v = requests.get(f"{host}/api/v1/model-versions/{vid}", timeout=20).json()
            if not v.get("modelId"):
                continue
            m = requests.get(f"{host}/api/v1/models/{v['modelId']}", timeout=20).json()
            text = "\n".join([str(m.get("description") or ""), str(v.get("description") or "")])
            text = re.sub(r"<(br|/p|/li|/h\d)[^>]*>", "\n", text, flags=re.I)
            text = html.unescape(re.sub(r"<[^>]+>", " ", text))
            lines = [re.sub(r"\s+", " ", ln).strip() for ln in text.splitlines()]
            hits = [ln for ln in lines if ln and any(k in ln.lower() for k in KEYWORDS) and len(ln) < 400]
            out = {"ok": True, "version_id": vid, "model": m.get("name"), "version": v.get("name"),
                   "url": f"{host}/models/{v['modelId']}?modelVersionId={vid}", "lines": hits[:15]}
            break
        except Exception as error:                      # noqa: BLE001
            out = {"ok": False, "error": f"{type(error).__name__}: {error}", "version_id": vid}
    if out.get("ok"):
        cache[vid] = out
        try:
            json.dump(cache, open(CIVITAI_CACHE, "w", encoding="utf-8"), indent=1, ensure_ascii=False)
        except OSError:
            pass
    return out
