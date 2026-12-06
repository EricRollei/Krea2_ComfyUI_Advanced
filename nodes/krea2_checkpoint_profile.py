# Copyright (c) 2026 Eric Hiss. All rights reserved.
# Licensed under the terms in LICENSE.md.
"""Eric Krea2 Checkpoint Profile (2026-11-18): wire between the Component Loader (or LoRA stack) and Ultra. At run time
Ultra applies the stored profile of the checkpoint actually loaded (per cell in a checkpoint sweep): sampler, schedule,
steps ... and measured shift-mu values by image size. A swept field beats the profile; the profile beats the panel.
Profiles live in checkpoint_profiles.json; the node's Save Profile button writes them (web/js/krea2_ckpt_profile.js)."""
from .. import _ckpt_profiles as P


class EricKrea2CheckpointProfile:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "krea2_pipeline": ("KREA2_PIPELINE",),
            "enabled": ("BOOLEAN", {"default": True,
                        "tooltip": "Off = the panel's settings, the profile is ignored."}),
            "style": (list(P.STYLES), {"default": "general",
                      "tooltip": "general, or a style layered over it: realistic (photo / detailed) or "
                                 "illustration (anime / clean)."}),
        }}

    RETURN_TYPES = ("KREA2_PIPELINE",)
    RETURN_NAMES = ("krea2_pipeline",)
    FUNCTION = "attach"
    CATEGORY = "Eric/Krea2"

    def attach(self, krea2_pipeline, enabled=True, style="general"):
        pipe = dict(krea2_pipeline or {})
        pipe["_ckpt_profile"] = {"enabled": bool(enabled), "style": style}
        name = P.pipeline_checkpoint(pipe)
        prof = P.resolve(name, style)
        if not enabled:
            text = "profile off - panel settings"
        elif not prof["found"]:
            text = f"no profile for {name}"
        else:
            parts = [f"{k} {v}" for k, v in prof["fields"].items()]
            for t in P.MU_KEYS:
                if prof[t]:
                    parts.append(t + " " + ", ".join(f"{a}MP {b:g}" for a, b in sorted(prof[t].items(), key=lambda x: float(x[0]))))
            text = f"{name} ({style}): " + ("; ".join(parts) or "empty")
        print(f"[EricKrea2-Profile] {text}")
        return {"ui": {"text": [text]}, "result": (pipe,)}


NODE_CLASS_MAPPINGS = {"EricKrea2CheckpointProfile": EricKrea2CheckpointProfile}
NODE_DISPLAY_NAME_MAPPINGS = {"EricKrea2CheckpointProfile": "Eric Krea2 Checkpoint Profile"}
