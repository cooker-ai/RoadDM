#!/usr/bin/env python3
"""Build pinned download manifests (run locally, output committed to n2/).

Produces setup/manifest_models.json, setup/manifest_data.json, setup/manifest_env.json.
Every entry carries size and sha256 so the runner only verifies and fetches.
"""
from __future__ import annotations

import json
import re
import subprocess
import sys
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
UA = {"User-Agent": "RoadDM-R1 manifest builder"}


def get_json(url):
    req = urllib.request.Request(url, headers=UA)
    with urllib.request.urlopen(req, timeout=60) as r:
        return json.loads(r.read().decode("utf-8"))


def hf_tree(repo, kind="model"):
    base = "https://huggingface.co/api/" + ("datasets/" if kind == "dataset" else "models/")
    return [x for x in get_json(f"{base}{repo}/tree/main?recursive=true") if x["type"] == "file"]


def hf_items(repo, dest_root, keep, kind="model", name_prefix=None):
    out = []
    for x in hf_tree(repo, kind):
        p = x["path"]
        if not keep(p):
            continue
        sha = (x.get("lfs") or {}).get("oid")
        pre = "datasets/" if kind == "dataset" else ""
        urls = [f"https://huggingface.co/{pre}{repo}/resolve/main/{p}",
                f"https://hf-mirror.com/{pre}{repo}/resolve/main/{p}"]
        out.append({"name": f"{name_prefix or repo}:{p}", "urls": urls,
                    "dest": f"{dest_root}/{p}", "size": x.get("size"), "sha256": sha})
    return out


def sd_keep(p: str) -> bool:
    if p.endswith((".json", ".txt")) and not p.startswith(".") and "/" in p or p == "model_index.json":
        return True
    if p.startswith(("tokenizer/", "tokenizer_2/")):
        return True
    return p.endswith(".fp16.safetensors") and p.split("/")[0] in {"unet", "vae", "text_encoder", "text_encoder_2"}


def models():
    items = []
    items += hf_items("sd2-community/stable-diffusion-2-1-base", "models/sd21_base", sd_keep)
    items += hf_items("sd2-community/stable-diffusion-2-1", "models/sd21_768", sd_keep)
    items += hf_items("stabilityai/stable-diffusion-xl-base-1.0", "models/sdxl_base",
                      lambda p: sd_keep(p) and not p.startswith(("vae_1_0/", "vae_decoder", "vae_encoder")))
    items += hf_items("madebyollin/sdxl-vae-fp16-fix", "models/sdxl_vae_fp16fix",
                      lambda p: p in {"config.json", "diffusion_pytorch_model.safetensors"})
    items += hf_items("openai/clip-vit-base-patch32", "models/clip_b32",
                      lambda p: p in {"config.json", "pytorch_model.bin", "merges.txt", "vocab.json",
                                      "tokenizer.json", "tokenizer_config.json", "special_tokens_map.json",
                                      "preprocessor_config.json"})
    items += hf_items("smp-hub/resnet34.imagenet", "models/smp_resnet34",
                      lambda p: p.endswith((".json", ".safetensors")))
    # torch-fidelity InceptionV3 (FID/KID) weights, pinned release asset
    items.append({"name": "inception-2015-12-05",
                  "urls": ["https://github.com/toshas/torch-fidelity/releases/download/v0.2.0/weights-inception-2015-12-05-6726825d.pth"],
                  "dest": "models/torch_fidelity/weights-inception-2015-12-05-6726825d.pth",
                  "size": None, "sha256": None})
    return items


def datasets():
    items = []
    items += hf_items("rimvydasrub/crackseg9k", "data/raw/crackseg9k",
                      lambda p: p.startswith("data/") or p == "README.md", kind="dataset")
    items += hf_items("kumuji/lost_and_found", "data/raw/lost_and_found",
                      lambda p: p in {"leftImg8bit.zip", "gtCoarse.zip", "labels.py", "README.md"}, kind="dataset")
    items += hf_items("kumuji/roadanomaly21_roadobstacle21", "data/raw/smiyc",
                      lambda p: p.startswith("RoadObstacle21/") or p == "README.md", kind="dataset")
    items.append({"name": "passos-cracks-potholes",
                  "urls": ["https://codeload.github.com/biankatpas/Cracks-and-Potholes-in-Road-Images-Dataset/zip/refs/heads/master"],
                  "dest": "data/raw/passos/master.zip", "size": None, "sha256": None})
    return items


def gh_release_asset(repo, tag, pattern):
    rel = get_json(f"https://api.github.com/repos/{repo}/releases/tags/{tag}")
    for a in rel["assets"]:
        if re.fullmatch(pattern, a["name"]):
            dig = (a.get("digest") or "").replace("sha256:", "") or None
            return {"url": a["browser_download_url"], "size": a["size"], "sha256": dig, "name": a["name"]}
    raise SystemExit(f"no asset {pattern} in {repo}@{tag}")


def env():
    items = []
    uv = gh_release_asset("astral-sh/uv", "0.8.22", r"uv-x86_64-unknown-linux-gnu\.tar\.gz")
    items.append({"name": "uv", "urls": [uv["url"]], "dest": "env/dl/" + uv["name"], "size": uv["size"], "sha256": uv["sha256"]})
    rel = get_json("https://api.github.com/repos/astral-sh/python-build-standalone/releases/latest")
    tag = rel["tag_name"]
    py = None
    for a in rel["assets"]:
        if re.fullmatch(r"cpython-3\.12\.\d+\+\d+-x86_64-unknown-linux-gnu-install_only\.tar\.gz", a["name"]):
            py = a
    if py is None:
        raise SystemExit("no python 3.12 build")
    items.append({"name": "python312", "urls": [py["browser_download_url"]], "dest": "env/dl/" + py["name"],
                  "size": py["size"], "sha256": (py.get("digest") or "").replace("sha256:", "") or None})
    # wheels resolved for cp312 / manylinux x86_64, torch cu128
    req = HERE / "setup" / "requirements.in"
    lock = HERE / "setup" / "requirements.lock"
    subprocess.run(["uv", "pip", "compile", str(req), "-o", str(lock), "--python-version", "3.12",
                    "--python-platform", "x86_64-manylinux_2_28", "--index-strategy", "unsafe-best-match",
                    "--extra-index-url", "https://download.pytorch.org/whl/cu128", "--no-header",
                    "--no-annotate", "-q"], check=True)
    pins = []
    for line in lock.read_text().splitlines():
        line = line.split("#")[0].strip()
        if line and "==" in line:
            n, v = line.split("==")
            pins.append((n.strip(), v.strip()))
    for n, v in pins:
        w = pick_wheel(n, v)
        items.append({"name": f"wheel:{n}=={v}", "urls": [w["url"]], "dest": "env/wheels/" + w["filename"],
                      "size": w["size"], "sha256": w["sha256"]})
    return items, tag


TORCH_IDX = "https://download.pytorch.org/whl/cu128"


def pick_wheel(name, ver):
    norm = re.sub(r"[-_.]+", "-", name).lower()
    if "+cu" in ver or norm in {"torch", "torchvision"}:
        html = urllib.request.urlopen(urllib.request.Request(f"{TORCH_IDX}/{norm}/", headers=UA), timeout=60).read().decode()
        for href in re.findall(r'href="([^"]+)"', html):
            fn = href.split("/")[-1].split("#")[0]
            fn_dec = urllib.request.unquote(fn)
            if (fn_dec.startswith(f"{norm.replace('-', '_')}-{ver}") and "cp312-cp312" in fn_dec
                    and "linux" in fn_dec and fn_dec.endswith("x86_64.whl")):
                sha = href.split("sha256=")[-1] if "sha256=" in href else None
                url = href if href.startswith("http") else "https://download.pytorch.org" + href.split("#")[0]
                return {"url": url.split("#")[0], "filename": fn_dec, "sha256": sha, "size": None}
        raise SystemExit(f"torch wheel not found {name} {ver}")
    d = get_json(f"https://pypi.org/pypi/{norm}/{ver}/json")
    cands = [u for u in d["urls"] if u["packagetype"] == "bdist_wheel"]

    def score(u):
        fn = u["filename"]
        if "py3-none-any" in fn or "py2.py3-none-any" in fn:
            return 1
        if "x86_64" not in fn or "linux" not in fn or "musllinux" in fn:
            return -1
        if "cp312" in fn or "abi3" in fn or "cp3-none" in fn:
            return 3
        if "py3-none" in fn:
            return 2
        return -1

    cands = sorted(cands, key=score, reverse=True)
    if not cands or score(cands[0]) < 0:
        raise SystemExit(f"no wheel for {name}=={ver}")
    u = cands[0]
    return {"url": u["url"], "filename": u["filename"], "sha256": u["digests"]["sha256"], "size": u["size"]}


def main():
    which = sys.argv[1:] or ["models", "data", "env"]
    if "models" in which:
        m = models()
        (HERE / "setup" / "manifest_models.json").write_text(json.dumps(m, indent=1))
        print("models", len(m), round(sum((x.get("size") or 0) for x in m) / 1e9, 2), "GB")
    if "data" in which:
        d = datasets()
        (HERE / "setup" / "manifest_data.json").write_text(json.dumps(d, indent=1))
        print("data", len(d), round(sum((x.get("size") or 0) for x in d) / 1e9, 2), "GB")
    if "env" in which:
        e, tag = env()
        (HERE / "setup" / "manifest_env.json").write_text(json.dumps(e, indent=1))
        print("env", len(e), round(sum((x.get("size") or 0) for x in e) / 1e9, 2), "GB (torch sizes unknown)", tag)


if __name__ == "__main__":
    main()
