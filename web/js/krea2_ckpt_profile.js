// Copyright (c) 2026 Eric Hiss. All rights reserved.
// Licensed under the terms in LICENSE.md.
//
// Eric_Krea2 - Checkpoint Profile node (2026-11-18): a live read-out of the profile that will apply to the checkpoint
// selected upstream (Component Loader), and a "Save Profile" button that stores ticked Ultra panel values plus measured
// shift-mu values by image size for that checkpoint + style. Server: /eric_krea2/ckpt_profile (GET) and /save (POST).

import { app } from "../../../scripts/app.js";
import { api } from "../../../scripts/api.js";

const NODE_CLASS = "EricKrea2CheckpointProfile";
const FIELDS = ["s1_sampler", "s1_schedule", "s1_steps", "s1_hybrid_steps", "s1_eta", "s1_noise", "s1_cfg",
  "s2_sampler", "s2_schedule", "s2_steps", "s2_start_step", "s2_end_step", "s2_eta",
  "s3_sampler", "s3_schedule", "s3_steps", "s3_start_step", "s3_end_step", "s3_eta",
  "turbo_guidance", "upscale_to_stage2", "upscale_to_stage3"];
const DEFAULT_TICK = new Set(["s1_sampler", "s1_schedule", "s1_steps", "s1_hybrid_steps"]);

const wv = (node, name) => { const w = (node?.widgets || []).find(x => x && x.name === name); return w ? w.value : undefined; };
const graphOf = (node) => node.graph || app.graph;
const linkOf = (g, id) => (g.links?.get ? g.links.get(id) : g.links?.[id]);

function upstreamCheckpoint(node, depth = 0) {
  if (!node || depth > 8) return "";
  const g = graphOf(node);
  const inp = (node.inputs || []).find(i => i && i.name === "krea2_pipeline");
  const link = inp && inp.link != null ? linkOf(g, inp.link) : null;
  const src = link ? g.getNodeById(link.origin_id) : null;
  if (!src) return "";
  const pick = wv(src, "transformer_pick");
  if (pick && pick !== "none") return String(pick);
  const path = wv(src, "transformer_path");
  if (path) return String(path);
  if (wv(src, "base_pipeline_path") !== undefined) return String(wv(src, "base_pipeline_path") || "");
  return upstreamCheckpoint(src, depth + 1);            // a LoRA stack or other pass-through node
}

function downstreamUltra(node, depth = 0) {
  if (!node || depth > 8) return null;
  const g = graphOf(node);
  for (const out of node.outputs || []) {
    for (const id of out.links || []) {
      const link = linkOf(g, id); const dst = link ? g.getNodeById(link.target_id) : null;
      if (!dst) continue;
      if (/Ultra/i.test(dst.comfyClass || dst.type || "")) return dst;
      const deeper = downstreamUltra(dst, depth + 1); if (deeper) return deeper;
    }
  }
  return null;
}

const short = (n) => String(n || "").replace(/\\/g, "/").split("/").pop();
function describe(p) {
  if (!p) return ["(checking...)"];
  if (!p.checkpoint) return ["no checkpoint found upstream"];
  if (!p.found) return [`${short(p.checkpoint)}: no profile yet - panel settings`, "Save Profile stores one."];
  const lines = [`${short(p.checkpoint)} (${p.style})`];
  for (const [k, v] of Object.entries(p.fields || {})) lines.push(`${k}: ${v}`);
  for (const t of ["mu_s1", "mu_refine"]) {
    const e = Object.entries(p[t] || {}).sort((a, b) => +a[0] - +b[0]);
    if (e.length) lines.push(`${t === "mu_s1" ? "mu S1" : "mu refine"}: ` + e.map(([a, b]) => `${a}MP ${b}`).join(", "));
  }
  if (p.notes) lines.push("notes: " + p.notes);
  return lines;
}

function el(tag, style, text) { const e = document.createElement(tag); if (style) Object.assign(e.style, style); if (text != null) e.textContent = text; return e; }

async function fetchProfile(ckpt, style) {
  const r = await api.fetchApi(`/eric_krea2/ckpt_profile?checkpoint=${encodeURIComponent(ckpt)}&style=${encodeURIComponent(style)}`);
  return await r.json();
}

async function openSave(node) {
  const ckpt = upstreamCheckpoint(node), style = String(wv(node, "style") || "general");
  if (!ckpt) { alert("No checkpoint found: wire the Component Loader (or a LoRA stack after it) into this node."); return; }
  const ultra = downstreamUltra(node);
  if (!ultra) { alert("Wire this node's output into the Ultra node first - Save Profile reads the Ultra panel's values."); return; }
  let prof = {}; try { prof = await fetchProfile(ckpt, style); } catch (e) { /* new profile */ }
  const stored = new Set(Object.keys(prof.fields || {}));
  const overlay = el("div", { position: "fixed", inset: "0", background: "rgba(0,0,0,.45)", zIndex: "10000" });
  const box = el("div", { position: "fixed", left: "50%", top: "5vh", transform: "translateX(-50%)", width: "min(720px,94vw)",
    maxHeight: "88vh", overflowY: "auto", padding: "14px", borderRadius: "8px", fontSize: "13px",
    background: "var(--comfy-menu-bg,#222)", color: "var(--fg-color,#ddd)", border: "1px solid var(--border-color,#555)" });
  box.appendChild(el("div", { fontWeight: "bold", fontSize: "15px", marginBottom: "6px" }, `Save profile: ${short(ckpt)} - ${style}`));
  box.appendChild(el("div", { opacity: ".75", marginBottom: "8px" },
    "Tick the Ultra panel values to store. Unticked fields keep the panel's value when this checkpoint runs. A sweep's swept fields always win."));
  const list = el("div", { display: "grid", gridTemplateColumns: "1fr 1fr", gap: "2px 16px" });
  const boxes = [];
  for (const k of FIELDS) {
    const v = wv(ultra, k); if (v === undefined) continue;
    const row = el("label", { display: "flex", gap: "6px", alignItems: "center", cursor: "pointer" });
    const cb = el("input"); cb.type = "checkbox"; cb.checked = stored.size ? stored.has(k) : DEFAULT_TICK.has(k);
    row.append(cb, el("span", null, `${k} = ${v}`)); list.appendChild(row); boxes.push({ k, v, cb });
  }
  box.appendChild(list);
  const tables = {};
  for (const [t, label] of [["mu_s1", "Shift mu for Stage 1, by image size (your measured values)"],
                            ["mu_refine", "Shift mu for the refine stages (S2 / S3), by image size"]]) {
    box.appendChild(el("div", { fontWeight: "bold", margin: "12px 0 4px" }, label));
    const wrap = el("div"); box.appendChild(wrap); tables[t] = wrap;
    const addRow = (mp = "", mu = "") => {
      const r = el("div", { display: "flex", gap: "6px", alignItems: "center", margin: "2px 0" });
      const a = el("input"); a.type = "number"; a.step = "0.1"; a.value = mp; a.placeholder = "MP"; a.style.width = "80px";
      const b = el("input"); b.type = "number"; b.step = "0.05"; b.value = mu; b.placeholder = "mu"; b.style.width = "80px";
      const x = el("button", { cursor: "pointer" }, "x"); x.onclick = () => r.remove();
      r.append(a, el("span", null, "MP  ->  mu"), b, x); wrap.appendChild(r);
    };
    Object.entries(prof[t] || {}).sort((p, q) => +p[0] - +q[0]).forEach(([a, b]) => addRow(a, b));
    const add = el("button", { cursor: "pointer", marginTop: "2px" }, "+ add size"); add.onclick = () => addRow();
    box.appendChild(add);
  }
  const civ = el("div", { margin: "12px 0 4px", padding: "6px 8px", border: "1px solid var(--border-color,#555)", borderRadius: "6px", fontSize: "12px" },
    "Looking up the fine-tuner's recommendation on Civitai...");
  box.appendChild(civ);
  api.fetchApi(`/eric_krea2/ckpt_civitai?checkpoint=${encodeURIComponent(ckpt)}`).then(r => r.json()).then(c => {
    civ.textContent = "";
    if (!c.ok) { civ.textContent = "Civitai: " + (c.error || "nothing found"); return; }
    civ.appendChild(el("div", { fontWeight: "bold", marginBottom: "4px" }, `From the Civitai page (${c.model || ""} ${c.version || ""}):`));
    if (!(c.lines || []).length) civ.appendChild(el("div", { opacity: ".75" }, "no sampler / steps / cfg advice found in the description"));
    (c.lines || []).forEach(ln => civ.appendChild(el("div", { margin: "1px 0" }, "\u2022 " + ln)));
  }).catch(e => { civ.textContent = "Civitai lookup failed: " + e.message; });
  box.appendChild(el("div", { fontWeight: "bold", margin: "12px 0 4px" }, "Notes"));
  const notes = el("textarea", { width: "100%", minHeight: "48px" }); notes.value = prof.notes || ""; box.appendChild(notes);
  const bar = el("div", { display: "flex", gap: "8px", justifyContent: "flex-end", marginTop: "10px" });
  const status = el("span", { marginRight: "auto", opacity: ".8" });
  const cancel = el("button", { cursor: "pointer" }, "Cancel"), save = el("button", { cursor: "pointer" }, "Save profile");
  bar.append(status, cancel, save); box.appendChild(bar);
  const close = () => overlay.remove();
  cancel.onclick = close; overlay.addEventListener("mousedown", e => { if (e.target === overlay) close(); });
  save.onclick = async () => {
    const fields = {}; boxes.filter(b => b.cb.checked).forEach(b => { fields[b.k] = b.v; });
    const read = (t) => { const o = {}; tables[t].querySelectorAll("div").forEach(r => { const [a, b] = r.querySelectorAll("input");
      if (a && b && a.value !== "" && b.value !== "") o[String(+a.value)] = +b.value; }); return o; };
    try {
      const r = await api.fetchApi("/eric_krea2/ckpt_profile/save", { method: "POST", headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ checkpoint: ckpt, style, fields, mu_s1: read("mu_s1"), mu_refine: read("mu_refine"), notes: notes.value }) });
      const j = await r.json(); if (!j.ok) throw new Error(j.error || "not saved");
      node._k2prof.key = ""; close();
    } catch (e) { status.textContent = "not saved: " + e.message; }
  };
  overlay.appendChild(box); document.body.appendChild(overlay);
}

app.registerExtension({
  name: "Eric.Krea2.CheckpointProfile",
  async nodeCreated(node) {
    if (!node || node.comfyClass !== NODE_CLASS || node._k2prof) return;
    const st = node._k2prof = { key: "", lines: ["(checking...)"] };
    const readout = {
      name: "profile_readout", type: "k2_profile_readout", value: "", serialize: false, options: { serialize: false },
      computeSize(width) { return [width, 8 + 15 * Math.max(1, st.lines.length)]; },
      draw(ctx, n, width, y) {
        ctx.save(); ctx.font = "12px sans-serif"; ctx.fillStyle = "#9fd3ff";
        st.lines.forEach((ln, i) => { let t = ln; while (t.length > 4 && ctx.measureText(t).width > width - 20) t = t.slice(0, -2);
          ctx.fillText(t === ln ? t : t + "...", 10, y + 14 + i * 15); });
        ctx.restore();
      },
    };
    node.addCustomWidget ? node.addCustomWidget(readout) : (node.widgets = node.widgets || []).push(readout);
    const btn = node.addWidget("button", "save_profile", null, () => openSave(node), { serialize: false });
    btn.label = "\u2605 Save Profile"; btn.serialize = false;
    const tick = async () => {
      const ckpt = upstreamCheckpoint(node), style = String(wv(node, "style") || "general"), on = wv(node, "enabled") !== false;
      const key = `${ckpt}|${style}|${on}`;
      if (key === st.key) return;
      st.key = key;
      if (!on) { st.lines = ["profile off - panel settings"]; }
      else if (!ckpt) { st.lines = ["no checkpoint found upstream"]; }
      else { try { st.lines = describe(await fetchProfile(ckpt, style)); } catch (e) { st.lines = ["profile lookup failed"]; } }
      const sz = node.computeSize?.(); if (sz && node.size && node.size[1] < sz[1]) node.setSize?.([node.size[0], sz[1]]);
      node.setDirtyCanvas(true, true);
    };
    node._k2profTimer = setInterval(() => { if (!document.hidden) tick(); }, 3000); tick();
    const removed = node.onRemoved; node.onRemoved = function () { clearInterval(node._k2profTimer); return removed?.apply(this, arguments); };
  },
});