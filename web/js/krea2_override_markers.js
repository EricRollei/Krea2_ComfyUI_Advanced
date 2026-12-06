// Copyright (c) 2026 Eric Hiss. All rights reserved.
// Licensed under the terms in LICENSE.md.
//
// Eric_Krea2 - override markers on the Ultra panel (2026-11-18). A field the Checkpoint Profile will set gets
// "<- profile" after its name; a field the wired Sweep Plan sweeps gets "<- sweep" (a sweep beats the profile). The
// widget's own value stays visible: it is what the panel would use without them. Checked every 4 s, only while the tab is visible; network only when the checkpoint/style changes (or every 30 s).

import { app } from "../../../scripts/app.js";
import { api } from "../../../scripts/api.js";

const wv = (node, name) => { const w = (node?.widgets || []).find(x => x && x.name === name); return w ? w.value : undefined; };
const graphOf = (node) => node.graph || app.graph;
const linkOf = (g, id) => (g.links?.get ? g.links.get(id) : g.links?.[id]);
const srcOf = (node, inputName) => {
  const g = graphOf(node); const inp = (node.inputs || []).find(i => i && i.name === inputName);
  const link = inp && inp.link != null ? linkOf(g, inp.link) : null; return link ? g.getNodeById(link.origin_id) : null;
};
function findUp(node, cls, depth = 0) {
  const src = srcOf(node, "krea2_pipeline"); if (!src || depth > 8) return null;
  return (src.comfyClass === cls) ? src : findUp(src, cls, depth + 1);
}
function loaderCheckpoint(node, depth = 0) {
  const src = srcOf(node, "krea2_pipeline"); if (!src || depth > 8) return "";
  const pick = wv(src, "transformer_pick"); if (pick && pick !== "none") return String(pick);
  const path = wv(src, "transformer_path"); if (path) return String(path);
  if (wv(src, "base_pipeline_path") !== undefined) return String(wv(src, "base_pipeline_path") || "");
  return loaderCheckpoint(src, depth + 1);
}

const CACHE = new Map();
async function profileKeys(ultra) {
  const prof = findUp(ultra, "EricKrea2CheckpointProfile");
  if (!prof || wv(prof, "enabled") === false) return new Set();
  const ckpt = loaderCheckpoint(prof), style = String(wv(prof, "style") || "general");
  if (!ckpt) return new Set();
  const key = ckpt + "|" + style;
  let hit = CACHE.get(key);
  if (!hit || Date.now() - hit.t > 30000) {
    try {
      const r = await api.fetchApi(`/eric_krea2/ckpt_profile?checkpoint=${encodeURIComponent(ckpt)}&style=${encodeURIComponent(style)}`);
      const p = await r.json(); const s = new Set(Object.keys(p.fields || {}));
      if (Object.keys(p.mu_s1 || {}).length || Object.keys(p.mu_refine || {}).length)
        ["distilled_shift", "shift_mu_s1", "shift_mu_s2", "shift_mu_s3"].forEach(k => s.add(k));
      hit = { t: Date.now(), keys: s }; CACHE.set(key, hit);
    } catch (e) { return new Set(); }
  }
  return hit.keys;
}

const GRID = { samplers: ["sampler"], schedulers: ["schedule"], steps: ["steps"], etas: ["eta"], noise_types: ["noise"],
  cfgs: ["cfg"], hybrid_steps: ["hybrid_steps"], windows: ["start_step", "end_step"] };
function sweepKeys(ultra) {
  const plan = srcOf(ultra, "sweep"); const s = new Set();
  if (!plan || wv(plan, "enabled") === false) return s;
  const mode = String(wv(plan, "mode") || "grid"), scope = String(wv(plan, "stage_scope") || "s1");
  const stages = scope === "all_stages" ? ["s1", "s2", "s3"] : [scope];
  const filled = (n) => String(wv(plan, n) ?? "").trim() !== "";
  if (mode === "combos") {
    for (const line of String(wv(plan, "combos_json") || "").split(/\r?\n/)) {
      const t = line.trim().replace(/,$/, ""); if (!t || t.startsWith("#")) continue;
      try { Object.keys(JSON.parse(t)).forEach(k => s.add(k)); } catch (e) { /* not a JSON line */ }
    }
  } else {
    for (const [field, suffixes] of Object.entries(GRID))
      if (filled(field)) stages.forEach(st => suffixes.forEach(x => s.add(`${st}_${x}`)));
    if (filled("mus")) { s.add("distilled_shift"); stages.forEach(st => s.add(`shift_mu_${st}`)); }
    if (filled("shift_modes")) s.add("distilled_shift");
    if (filled("megapixels")) s.add("s1_megapixels");
  }
  return s;
}

async function mark(ultra) {
  const sw = sweepKeys(ultra), pf = await profileKeys(ultra);
  let changed = false;
  for (const w of ultra.widgets || []) {
    if (!w || !w.name || w.type === "button") continue;
    if (w._k2orig === undefined) w._k2orig = w.label ?? null;
    const base = w._k2orig ?? w.name;
    const want = sw.has(w.name) ? `${base}  \u2190 sweep` : pf.has(w.name) ? `${base}  \u2190 profile` : (w._k2orig ?? undefined);
    if (w.label !== want) { w.label = want; changed = true; }
  }
  if (changed) ultra.setDirtyCanvas(true, true);
}

app.registerExtension({
  name: "Eric.Krea2.OverrideMarkers",
  async setup() {
    setInterval(() => {
      if (document.hidden) return;                  // nothing to update in a hidden tab
      for (const node of (app.graph?._nodes || [])) {
        if (node.comfyClass === "EricKrea2MultistageUltraV2") mark(node).catch(() => {});      // profiles + sweeps are V2
      }
    }, 4000);
  },
});