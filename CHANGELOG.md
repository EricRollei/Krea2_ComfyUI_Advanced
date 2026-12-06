# Changelog

All notable changes to Eric_Krea2 are documented here. Format loosely based on
[Keep a Changelog](https://keepachangelog.com/).

## 1.8.0 - December 2026

### Added
- **Eric Krea2 Checkpoint Profile** node: per-checkpoint settings (general / realistic / illustration styles)
  with measured shift-mu points by megapixels; user profiles in `checkpoint_profiles.json`, example in `defaults/`.
- Civitai recipe lookup for the Save Profile dialog (`/eric_krea2/ckpt_civitai`, cached locally).
- Sweep To Preset: new appended `target` and `profile_style` inputs to promote a cell into a checkpoint profile.
- Override markers on Multistage Ultra V2 (`krea2_override_markers.js`; polls lightly, paused on hidden tabs).

### Changed
- Trigger join defaults to `period` (was `comma`) in the LoRA, LoRA Stack and Ultra V2 nodes; the prompt body
  after the trigger is capitalised.
- Sweep info txt lists each checkpoint, with blank lines before the LoRA list and Files.
- Sweep contact-sheet `tile_px` default 768 -> 1024.
- `data/lora_triggers.json` is no longer tracked: it is a local cache of the user's own LoRAs and is rebuilt
  automatically.

## 1.7.0 - November 2026

Versions 1.3 to 1.6 were documented only in the README's What's New, now
[docs/WHATS_NEW.md](docs/WHATS_NEW.md), which has the month-by-month detail.

### Added
- **Eric Krea2 Hybrid Sigma Handoff** node: hybrid handoff by sigma, per-stage SDE band, churn form.
- Trajectory probe; LoRA picks by creator, one pick per prompt and `#random` word options in the
  Sweep Plan; `negpip_negative` field on the Negative Guidance node.
- Sweep files, review, share sheets and word-option helpers (`_sweep_files.py`, `_sweep_review.py`,
  `_sweep_sheets.py`, `_sweep_words.py`), sweep counter / active-indicator / trigger-mode / widget-repair
  front-end scripts.

- **Eric Krea2 Sweep Checkpoints** node and checkpoint sweeps: several Turbo checkpoints in one sweep
  folder, contact sheets per checkpoint plus a combined one, `checkpoint` and `uniq_ckpt` columns, all
  models unloaded afterwards.
- Shipped starter presets in `defaults/` (copied on first run; the user's sigma, sweep and loader preset
  files are no longer tracked by git).

### Fixed
- **NegPiP `in_place` + long prompts gave pure-noise images.** When prompt + NegPiP negatives (incl. the
  `negpip_negative` field) exceeded the 507-token text budget, flagged positions computed on the uncut text
  landed on the template's closing tokens; negating `assistant` destroyed the conditioning. Only kept prompt
  tokens are flagged now, and negative phrases cut off by the budget move to lifted rows, so the whole
  negative list still applies.
- `combos_file` with one JSON object per line was rejected ("Extra data") - now read as documented.
- Sweep cells now record the Negative Guidance (`guidance`) and Hybrid Sigma Handoff (`sampling`) settings
  in their PNG chunk; the NegPiP outcome per cell (tokens flagged, phrases lifted) is in the manifest and a
  `negpip` CSV column.

### Changed
- `distilled_shift` defaults to `resolution` (was `fixed`): a mu sweep showed the resolution rule matches
  the visually best Stage 1 shift from 2 to 4 MP; `fixed` 1.15 under-shifts above ~2 MP (over-detail,
  the wet look). Saved workflows keep their own value.
- `churn_form` defaults to `rf` everywhere.
- README reorganised into an overview plus pages under `docs/`; new sections on the wet effect and on
  hand-written sweep `combos` cells (`docs/SWEEPS.md`).
## 1.2.0

### Added - automatic LoRA trigger words
- **New `_trigger_words.py` + `data/lora_triggers.json` cache** - looks up a
  LoRA's trigger words from safetensors metadata and Civitai, cached locally so
  only the first sighting of a file touches the network.
- **`Eric Krea2 LoRA` / `LoRA Stack` nodes** gain `trigger_words` and `prompt`
  outputs (appended at the end so saved workflows keep working) plus
  `fetch_triggers`, `add_triggers` (off/prepend/append), and `force_refetch`
  controls. With `add_triggers` on, found triggers are merged into the prompt
  passthrough without duplicating triggers already present.

### Fixed - multi-LoRA stacking
- **Adapter-collision false negative**: the live-layer count is now filtered to
  the adapter being loaded. Previously the unfiltered total did not grow when a
  2nd+ adapter landed on modules an earlier adapter already covered, which
  false-negatived the load and deleted a correctly-loaded adapter.
- **PEFT-wrap tolerant lookups**: once any adapter wraps a Linear, PEFT renames
  its `X.weight` param to `X.base_layer.weight`. Direct loaders and the Krea->
  diffusers converter now fall back to the `base_layer` key, so LoRAs beyond the
  first in a stack validate and apply.
- **Tensor-truthiness bug** in the direct-load fallback: `params.get(a) or
  params.get(b)` on a present tensor raised "Boolean value of Tensor ...
  ambiguous", making the whole fallback path unreachable. Replaced with explicit
  `None` checks.

## Unreleased

### Added - reference-latent edit pathway (EXPERIMENTAL, untested on live model)
- **New `Eric Krea2 Reference Latents (Edit)` node + `_ref_latents.py`** - diffusers
  implementation of ai-toolkit's "index_timestep_zero" reference method (mechanism
  per ostris/ComfyUI-Krea2-Ostris-Edit, reimplemented against our installed
  `transformer_krea2.py`, not copied): references are VAE-encoded via
  `standard_encode`, flow-packed, appended to the image token sequence with RoPE
  axis-0 index i+1 and **t=0** modulation, and sliced out of the prediction. The
  Ultra node gains an optional `ref_latents` input; the transformer-forward wrap is
  installed/removed around generation (cancel-safe, covers both the pipe() and
  res-solver call paths, LoRA-transparent). Requires an edit-trained LoRA (e.g. the
  Civitai Krea 2 Style Reference LoRA @1.0); Turbo/guidance-0 intended (with CFG,
  refs condition both passes and partially cancel). kv_cache mode not implemented.

### Changed - prompt nodes follow the community Krea-2 outline
- **`Eric Krea2 Prompt`**: new optional `pose_action`, `appearance_clothing`,
  `props_materials` fields; output is now TWO paragraphs (P1 subjects+backdrop,
  P2 visual treatment) with `style_medium` moved LAST (was 2nd). All old fields
  kept, so saved workflows load; output text (and therefore images) changes.
- **`Eric Krea2 Magic Prompt`**: default expander system prompt rewritten to the
  two-paragraph subject->...->aesthetic ordering (HF Krea-2-Turbo discussion #4),
  prose-not-keywords, ~350-word cap; `status` now warns when the expansion's
  heuristic Qwen3-VL token count likely exceeds the 512-token encode budget
  (which the pipeline truncates silently).

### Added - LoRA & decode-VAE quality-of-life
- **Ultra widget reorder (BREAKING for saved workflows)** - panel now groups
  framing/output-prep fields up top (`crop_bottom` / `crop_overgen` /
  `init_match_size` / `width` / `height` moved to just after `seed_mode`) so the
  S1 color block is contiguous, and `s1_s2_upscale_vae` moved to sit directly
  above `upscale_to_stage2` (all three stage-transition fields now adjacent to
  their stage). Positional `widgets_values` in previously saved workflows will
  misalign on load - re-apply an ultra preset (name-keyed, unaffected) or
  re-check values, then re-save.
- **Per-stage color coding (new `krea2_stage_colors.js`)** - the Ultra V1/V2,
  Sigmas, and Multi-LoRA nodes now draw a pure `onDrawForeground` overlay (no
  widgets added, so `widgets_values` / saved workflows are untouched): a full
  color outline frames each contiguous stage group, with a gutter bar +
  vertical S1/S2/S3 tag inside it, and inner focus rings around the
  stage-transition fields (`upscale_to_stage2` / `upscale_to_stage3` /
  `s1_s2_upscale_vae`) in the color of the stage they feed INTO. Each group
  gets a translucent color wash over its whole block (reads at overview zoom),
  line widths are zoom-compensated, single-row groups draw only a gutter tick
  (no box-per-row on Multi-LoRA), and beneath the stage hues two muted neutral
  families cover the rest of the Ultra panel: general/setup (slate `#7e93ad`,
  tag GEN) and conditioning/experimental (lavender `#a48ae0`, tag CND);
  preset dropdowns and prompt boxes stay bare deliberately. On the Ultra
  nodes, INACTIVE stages dim live (desaturated/darker + "S2 OFF" tag):
  `upscale_to_stage2 == 0` dims S2+S3, `upscale_to_stage3 == 0` dims S3
  (S3 requires S2, mirroring generate()). Palette
  matches the sigmas-preview plot (S1 cyan `#4fd1e0`, S2 orange `#f0a030`,
  S3 green `#7bd66a`) so the package speaks one color language.
- **Apply LoRA: presets + on/off toggle** - the single Apply-LoRA node now has an
  `enabled` toggle (OFF = pass the pipeline through untouched without clearing
  the panel) and its own preset system (`apply_lora_preset` dropdown + ★ Save
  Preset button, library `apply_lora_presets.json`, section `apply_lora`). Kept
  separate from the MultiLoRA `lora` section because the widget names differ.
  New widgets are appended at the END of the panel so existing workflows'
  positional `widgets_values` still line up. (It already had a `settings`
  output - unchanged.)
- **Decode VAE Loader: models/vae dropdown + presets** - new `vae_name` dropdown
  populated from ComfyUI's registered `models/vae` folders (incl.
  extra_model_paths); a pick takes precedence over the free-form `vae_source`
  and resolves through `folder_paths.get_full_path`. Plus a `decode_vae_preset`
  dropdown + ★ Save Preset (library `decode_vae_presets.json`, section
  `decode_vae`). Both appended at the end of the panel for workflow back-compat.
  Note: the pick must still be a Wan-2.1-family / Qwen-Image VAE
  (AutoencoderKLWan) - SD/SDXL/FLUX VAEs in that folder will not load.

### Changed - Multi-LoRA per-slot per-stage strengths (BREAKING)
- **`strength_i` replaced by `strength_is1` / `strength_is2` / `strength_is3`** -
  each slot now exposes its S1/S2/S3 stage weights directly (set all three equal
  for the old uniform behaviour). The single-strength + per-stage-toggle design
  was judged too busy for a multi-stack. BREAKING for saved workflows containing
  the MultiLoRA node: the widget count per slot changed, so positional
  `widgets_values` misalign - re-set the node once and re-save. No saved
  `lora_presets.json` existed at the time of the change; old-shape presets /
  API prompts that still carry `strength_i` are honoured as the fallback for
  all three stages. The image-recipe → preset bridge (`lora_list_to_slots`)
  now emits the per-stage keys from `weight_s1/s2/s3`.

### Added - INT8 ConvRot checkpoint support (component loader)
- **INT8 / INT8-ConvRot dequantization** - the component loader's single-file
  paths (transformer and text encoder) now load native-ComfyUI INT8 checkpoints,
  including the **ConvRot** variant that is becoming the community-standard
  8-bit format (natively supported by ComfyUI since v0.27.0, quality ≈ GGUF Q8).
  `_dequant_comfy_fp8` grew into `_dequant_comfy_quant` (old name aliased):
  per-row `[out, 1]` and tensorwise scalar `weight_scale` tensors are both
  applied, and layers flagged `convrot` get the group-wise **regular-Hadamard
  un-rotation** after the scale multiply. The rotation matrix (Kronecker powers
  of the 4x4 regular Hadamard, / sqrt(n)) is symmetric-orthogonal - its own
  inverse - mirroring `comfy_kitchen.tensor.int8_utils` exactly; verified
  round-trip recovery corr 0.99997 vs 0.06 without it (the "pure noise" a
  ConvRot file previously decoded to). Runs on GPU in fp32 alongside the fp8
  dequant.
- **Per-layer quant-config discovery** - which layers are rotated is read from
  BOTH the file-level safetensors `__metadata__._quantization_metadata` (parsed
  from the raw header, since `safetensors.load_file` drops it) and per-layer
  `<module>.comfy_quant` marker tensors, including markers mis-saved as bf16
  byte values by some converters. Names are prefix-stripped
  (`model.diffusion_model.` etc.) so lookups line up with either key style; the
  nested `params` fallback the native ComfyUI loader accepts is honoured too.
- **Loud failure on broken quants** - an INT8 weight with no companion
  `weight_scale`, or a ConvRot layer whose width is incompatible with the group
  size, now logs a clear warning instead of silently loading garbage.

### Changed - ~10x faster component-loader model init
- **Meta-device instantiation** - the single-file transformer / text-encoder /
  VAE overrides (and the GGUF path in `_gguf_utils`) now build the model
  skeleton under accelerate's `init_empty_weights(include_buffers=False)` and
  load with `load_state_dict(assign=True)`. Previously `from_config` /
  `Qwen3VLModel(cfg)` ran a full random-weight initialization on CPU in fp32 -
  kaiming / trunc-normal passes over every tensor that `load_state_dict`
  immediately overwrote - costing ~50s for the 12.8B transformer and ~215s for
  the 4B Qwen3-VL TE (≈90% of a ~298s cold load, with the CPU/RAM churn to
  match). Params now start on the meta device (zero alloc, zero init) while
  buffers stay real so computed values (rotary tables) remain correct; cold
  component loads drop to roughly plain-loader speed (~30s). Falls back to the
  old full init if accelerate is missing.
- **Missing-key guard** - with meta init a key absent from the checkpoint is
  left as a meta tensor (crash or garbage at inference) rather than "randomly
  initialized", so the loader now verifies every parameter was materialized and
  raises with the offending names instead of limping on.
- **Dropped a redundant full-state-dict dtype cast** after the transformer key
  remap (dequant already emits target-dtype tensors); saves a transient
  ~25 GB RAM copy on the 12.8B model.

### Added - upscale-VAE downsample modes & clarity
- **Per-stage `eta`** - the single global `eta` widget on the Multi-Stage Ultra
  node is replaced by `s1_eta` / `s2_eta` / `s3_eta` (each 0-1, default 0.1) so
  SDE churn can be tuned independently per stage. Legacy graphs with a saved
  `eta` still load (it fans out to all three).
- **`upscale_vae_mode` downsample variants** - the dropdown gains
  `s2-s3`, `s2-s3 with downsample`, `final decode`, `final decode with
  downsample`, `both`, `both with downsample`, and `both with final decode
  downsample` (old `inter_stage` / `final_decode` still load as aliases). The
  "with downsample" S2->S3 modes keep the trained 2x VAE's learned detail but
  resample down to your `upscale_to_stage3` factor instead of forcing 4x area;
  `upscale_between_stages` takes an optional `target_h/target_w` (GPU-native
  bicubic+antialias) to do this. The final-decode downsample routes through
  `decode_latents_with_upscale_vae`'s new `downsample_override`.
- **Resolution-chain readout & forced-field labels** - a new
  `POST /eric_krea2/resolution_chain` endpoint realizes the real
  S1->S2->S3->decode sizes with the same math `generate()` runs, drawn under the
  Ultra node (`krea2_upscale_hints.js`). The same helper relabels
  `upscale_to_stage2/3` when a connected VAE overrides them (e.g.
  "[VAE 2x -> 4x area, ignored]"), exposing the cascade footgun where
  `both` + `s1_s2_upscale_vae` silently balloons the final size.

### Changed
- `upscale_to_stage2/3` tooltips now spell out that they are **area** (megapixel)
  factors and note exactly when a connected upscale VAE ignores or respects them.

## 2026-07 - Multi-stage sampling, presets & img2img toolkit

A large development cycle that turned the pack from a text-to-image generator into
a full production toolkit: img2img, a reusable preset/settings system, a shared
scheduler library, extra RES/DEIS samplers, and resolution/latent helpers.

### Added - samplers (custom flow-matching solvers, `_res_solver.py`)
- **`res_2m`** - RES 2nd-order exponential *multistep* solver, re-implemented from
  the exponential-integrator math (arXiv:2308.02157) in data-prediction form.
  Same model-call cost as Euler but sharper, and it honours a *noisy early-stop*
  (`end_step < steps`) so a stage can hand a still-noisy latent to the next.
- **`res_2s`** - RES 2nd-order *single-step* exponential Runge-Kutta (midpoint
  predictor + corrector, 2 model evals/step). Self-starting, so it is the
  strongest choice at very low step counts. *Why:* the RES4LYF community reports
  `res_2s` + a `beta`/`beta57` schedule as the best Stage-1 draft combo.
- **`deis_3m` / `deis_4m`** - DEIS 3rd/4th-order *multistep* (arXiv:2204.13902),
  specialised to rectified flow as an **exponential integrator in $t=-\log\sigma$**:
  the flow ODE is `dx/dt = x0 - x`, so each step is `x_{i+1} = e^{-h} x_i + ∫ e^{τ-h}
  P(τ) dτ` with `P` the Lagrange fit of the data prediction through the last
  `max_order` steps (1 model eval/step, same cost as Euler, very smooth). *Why:*
  reported best for the Stage-2 refine paired with a `bong_tangent` schedule. The
  bounded `e^{τ-h}` kernel keeps the extrapolation stable on non-uniform schedules
  (an earlier raw-σ velocity-integration form left residual noise on karras/beta/
  bong_tangent curves and was replaced).
- All four solvers are model-decoupled (take a `denoise_fn` closure), support the
  ancestral **`eta`** SDE path, fall back to a clean flow-Euler at the terminal
  σ→0 step, and ship with a CPU self-test (`python _res_solver.py`) that verifies
  constant-x0 convergence to ~machine-epsilon. No RES4LYF/k-diffusion code is
  imported - the algorithms are recreated from the papers.

### Added - schedules (shared curve library, `_sigmas.py`)
- Central `build_sigmas(...)` used by both the sampler nodes and the new Sigmas
  node, exposing curves: `linear`, `balanced`, `karras`, `beta57`, `beta`,
  `bong_tangent`, `exponential`. *Why:* one source of truth so a schedule looks
  identical whether picked on the stage or driven from the Sigmas node.
- **`EricKrea2Sigmas`** node - per-stage schedule overrides (S1/S2/S3) with a
  `detail_bias` control (shifts sigma spacing toward fine detail vs. structure)
  and Beta α/β shape knobs, emitted as a `KREA2_SIGMAS` bundle that the Ultra
  nodes fold into their recipe.
- **Live sigma-curve preview** on the Sigmas node (web JS + `POST
  /eric_krea2/preview_sigmas`): draws all three stage curves (y = noise level,
  x = step) realized by the same `build_sigmas` used at sample time, so the
  abstract knobs become a picture; disabled stages are dimmed/dashed.

### Added - img2img
- **`EricKrea2VAEEncode`** - encodes an `IMAGE` into a `KREA2_LATENT` (the img2img
  primitive), matching the packed 16-channel f8 latent format.
- Stage 1 of the Ultra node now accepts an optional **`init_latent`**: it is
  re-noised at `s1_start_step` and denoised over `[s1_start_step, s1_end_step]`,
  so denoise-strength is set by the step window (no separate float). `init_match_size`
  preserves the source resolution/aspect.

### Added - resolution & latent helpers
- **`EricKrea2Resolution`** - pick a size once from `aspect_ratio` + `megapixels`
  (mirrors the Ultra node's math) *or* derive width/height from a source `image`
  for img2img. Outputs `width`/`height`/`dims` (to drive the Ultra node's new
  `width`/`height` inputs) plus a blank `KREA2_LATENT` canvas (noise or zeros).
- **`EricKrea2LatentResize`** - resize a `KREA2_LATENT` in latent space (no VAE
  round-trip) via the norm-preserving bislerp interpolation used between stages;
  `scale` / `dimensions` / `megapixels` modes, up or down.
- The Ultra base node gained optional **`width`/`height`** inputs (0 = derive from
  aspect+MP; both > 0 override Stage 1; `init_match_size` still wins). *Why:* lets
  the Resolution node size Stage 1 exactly, including to a source image.

### Added - presets & settings system
- Generalised preset backend (`server.py`, `_settings.py`) with named JSON presets
  per **section** (`ultra`, `loader`, `lora`, `sigmas`), a ★ Save Preset button
  (web JS), and a `<section>_presets.json` store. *Why:* reusable, shareable
  configs without retyping widget values.
- **`EricKrea2ComponentLoader`** and **`EricKrea2MultiLoRA`** gained preset
  dropdowns; the LoRA stack applies presets headlessly.
- **`EricKrea2MergeSettings`** - merges section recipe strings (dict sections
  updated, `lora` lists concatenated) into one `KREA2_SETTINGS`.
- **`EricKrea2SettingsFromImage`** - reads an image's embedded generation settings
  back into a `KREA2_SETTINGS` recipe for one-click reproduction.
- **`EricKrea2MultistageUltraV2`** - preset-driven variant of the Ultra node that
  serialises its widgets (including `sigmas`, `width`/`height`) into a single
  reproducible recipe.

### Added - LoRA & utility nodes
- **`EricKrea2ApplyLoRA` / `EricKrea2UnloadLoRA` / `EricKrea2DiagnoseLoRA`** -
  apply, cleanly remove, and inspect LoRA adapters on the cached pipeline.
- **`EricKrea2UnloadModels`** - free VRAM on demand.
- **`EricKrea2SaveLatentDebug`** and **`EricKrea2LatentToComfy`** - debug/save a
  packed latent and bridge `KREA2_LATENT` → ComfyUI `LATENT`.

### Changed
- The Ultra node's per-stage `*_sampler` widgets now list all five solvers with
  tooltips documenting the recommended pairings (`res_2s`+`beta57` for S1;
  `deis_3m`/`deis_4m`+`bong_tangent` for S2/S3).

### Notes
- `res_2s` runs 2 model evals per step, so that stage takes ~2x the wall-clock the
  step-count progress bar implies (cosmetic only).
- DEIS with `eta > 0` uses the standard ancestral approximation (integrate the
  deterministic part to `sigma_down`, then inject `sigma_up` noise).

## 2026-06 - Initial release

### Added
- **`EricKrea2Loader`** - loads `Krea2Pipeline` (Raw or Turbo) via
  `from_pretrained`, auto-detects `is_distilled` from `model_index.json`, applies
  a selectable `attention_backend` (`auto`/`flash`/`sage`/`sdpa`, with safe
  fallback to SDPA), and caches the pipeline in VRAM.
- **`EricKrea2Generate`** - text-to-image; emits `IMAGE` and a chainable
  `KREA2_LATENT` from a single `output_type="latent"` pass. `auto_settings`
  selects 8 steps / guidance 0 for Turbo and 28 / 4.5 for Raw.
- **`EricKrea2Multistage`** - up to 3-stage progressive high-res (draft → bislerp
  latent upscale → partial re-noise → re-denoise). Resolution-aware via the
  flow-matching scheduler's dynamic shift; `mu` fixed to 1.15 on distilled
  checkpoints. Intended for the Raw checkpoint; warns on Turbo.
- **`EricKrea2UpscaleVAELoader` / `EricKrea2Decode`** - the spacepxl Wan 2×
  upscale decoder applied to Krea 2 latents (shared `AutoencoderKLQwenImage`
  latent space), with tiled decode + cosine tile-seam blending for large outputs.
- **`EricKrea2VAEDecode`** - plain 1× decode of a `KREA2_LATENT`.
- **`EricKrea2Prompt`** - assembles structured fields into a dense, comma-joined
  natural-language prompt; auto-quotes text-to-render.
- **`EricKrea2MagicPrompt`** - LLM prompt expander against any OpenAI-compatible
  endpoint (LM Studio / Ollama), with model auto-detection and support for
  loading Krea's `expansion.txt` as the system prompt.

### Notes
- Self-contained: the latent pack/unpack, bislerp upscale, flow-match re-noise,
  sigma-shift math, and upscale-decode helpers are bundled, so the pack has no
  dependency on Eric_Qwen_Edit or any other node pack.
- Requires a diffusers build that includes `Krea2Pipeline` (later than
  `0.39.0.dev0`); install from source with `--force-reinstall` since the version
  string is unchanged.
