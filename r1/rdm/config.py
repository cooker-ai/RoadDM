"""Shared configuration for the RoadDM R1 experiments (single source of truth)."""
from __future__ import annotations

import os
from pathlib import Path

WORK = Path(os.environ.get("RDM_WORK", str(Path.home() / "rdm_local")))
RESULTS = Path(os.environ.get("RDM_RESULTS", str(WORK / "results")))
MODELS = WORK / "models"
DATA = WORK / "data"
PREP = DATA / "prep"
CACHE = WORK / "cache"
ART = WORK / "artifacts"

# ---------------------------------------------------------------- backbones
BACKBONES = {
    # key: (folder, family, native resolution, scheduler, guidance)
    "sd21b": {"dir": "sd21_base", "family": "sd", "native": 512, "sampler": "ddim", "cfg": 7.5,
              "hf": "sd2-community/stable-diffusion-2-1-base"},
    "sd21v": {"dir": "sd21_768", "family": "sd", "native": 768, "sampler": "ddim", "cfg": 7.5,
              "hf": "sd2-community/stable-diffusion-2-1"},
    "sdxl": {"dir": "sdxl_base", "family": "sdxl", "native": 1024, "sampler": "euler", "cfg": 5.0,
             "hf": "stabilityai/stable-diffusion-xl-base-1.0", "vae": "sdxl_vae_fp16fix"},
}
# resolution-aware routing of RoadDM: SD 2.1 below 1024, SDXL at 1024
ROUTE = {512: "sd21b", 768: "sd21v", 1024: "sdxl"}
# backbone used by the SD 2.1 family at a non-native resolution (grid study)
SD21_FOR_RES = {512: "sd21b", 768: "sd21v", 1024: "sd21v"}

STEPS = 60          # sampling steps K
# Fixed negative prompt of every generated image (all branches, all prompt conditions). The viewpoint probe
# (rdm/probe_prompts.py, rounds 1-2) showed that without it SD 2.1 often renders nadir drone views, side-on aerial
# views or eye-level close-ups instead of the elevated view of a gantry camera along the lanes.
NEGATIVE = ("aerial view, top-down view, bird's-eye view, drone photo, satellite image, map, dashboard, car interior, "
            "windshield, close-up, portrait, illustration, cartoon, painting, drawing, 3d render, text, watermark, logo")
T_TAP = 1           # diffusion timestep at which features are tapped (train and inference)
TAP_SEED = 1234     # noise seed for the tap pass (deterministic per sample: TAP_SEED + index)

# ---------------------------------------------------------------- categories
CATEGORIES = {
    # v3 (gantry/ITS highway surveillance cameras): the categories of the revision
    "thrown": {"phrase": "debris", "tap_prompt": "a highway surveillance camera photo of debris lying in a lane",
               "dataset": "RAOD"},
    "pedestrian": {"phrase": "pedestrian", "tap_prompt": "a highway surveillance camera photo of a pedestrian on the highway",
                   "dataset": "TUMTraf-Accid3nD"},
    # v2 categories (top-down / vehicle-mounted cameras), kept for the archived runs only
    "crack": {"phrase": "crack", "tap_prompt": "a photo of a crack on an asphalt road surface",
              "dataset": "CrackSeg9k"},
    "pothole": {"phrase": "pothole", "tap_prompt": "a photo of a pothole on an asphalt road",
                "dataset": "Cracks and Potholes in Road Images"},
    "obstacle": {"phrase": "obstacle", "tap_prompt": "a photo of an obstacle lying on the road",
                 "dataset": "Lost and Found"},
}

N_LABEL = int(os.environ.get("RDM_N_LABEL", "300"))   # labelled real images used to train a label branch
N_TEST = int(os.environ.get("RDM_N_TEST", "200"))     # held-out real test images per category
POOL_MAX = 2000                                         # stored training pool per category


def bb_dir(key: str) -> Path:
    return MODELS / BACKBONES[key]["dir"]
