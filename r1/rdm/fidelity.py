"""Image fidelity of a generated set against real images of the same category.

KID (unbiased, polynomial kernel, 10 subsets) and FID from the torch-fidelity InceptionV3
pool features; real reference = the category's held-out test images resized to the set's
resolution. CLIP-T: 100 * cosine(image, category reference text) with CLIP ViT-B/32.
Realism (C2ST): 5-fold accuracy of a logistic regression on CLIP image embeddings that separates the
generated images from the held-out real frames (0.5 = indistinguishable), with the accuracy of real label
frames vs the held-out frames as reference; and the same test against the label frames, with the remaining
real pool frames (used by no model) vs the label frames as reference. Camera agreement: share of images whose most
likely CLIP zero-shot description is the highway surveillance camera (CAMERA_TEXTS), with the held-out real frames
as reference. Memorisation: nearest-neighbour cosine of each generated image
to the label frames on which the domain adapter is fitted, against the same statistic of held-out frames.
Writes RESULTS/fidelity/<set>.json.
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from . import config as C
from .cache import load_pair, splits

REF_TEXT = {"thrown": "a highway surveillance camera photo of debris lying in a lane",
            "pedestrian": "a highway surveillance camera photo of a pedestrian on the highway",
            "crack": "a photo of a crack on an asphalt road surface",
            "pothole": "a photo of a pothole on an asphalt road",
            "obstacle": "a photo of an object lying on the road"}


def _ensure_inception():
    hub = Path(torch.hub.get_dir()) / "checkpoints"
    hub.mkdir(parents=True, exist_ok=True)
    src = C.MODELS / "torch_fidelity" / "weights-inception-2015-12-05-6726825d.pth"
    dst = hub / src.name
    if src.exists() and not dst.exists():
        shutil.copy(src, dst)


def _ref_dir(cat, res, tmp):
    d = Path(tmp) / f"ref_{cat}_{res}"
    d.mkdir(parents=True, exist_ok=True)
    for sid in splits(cat)["test"]:
        img, _ = load_pair(cat, sid, res)
        Image.fromarray(img).save(d / f"{sid}.png")
    return d


@torch.no_grad()
def clip_score(paths, text):
    from transformers import CLIPModel, CLIPProcessor
    p = C.MODELS / "clip_b32"
    model = CLIPModel.from_pretrained(p).eval()
    proc = CLIPProcessor.from_pretrained(p)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    model.to(dev)
    t = proc(text=[text], return_tensors="pt", padding=True).to(dev)
    s = []
    for k in range(0, len(paths), 32):
        ims = [Image.open(x).convert("RGB") for x in paths[k:k + 32]]
        iv = proc(images=ims, return_tensors="pt").to(dev)
        o = model(input_ids=t["input_ids"], attention_mask=t["attention_mask"], pixel_values=iv["pixel_values"])
        ie = o.image_embeds / o.image_embeds.norm(dim=-1, keepdim=True)
        te = o.text_embeds / o.text_embeds.norm(dim=-1, keepdim=True)
        s += (100 * (ie @ te.T)[:, 0].clamp(min=0)).cpu().tolist()
    return float(np.mean(s)), float(np.std(s))


# zero-shot camera check: the first text is the camera of the target domain, the others the failure modes seen in
# the viewpoint probe (nadir drone views, in-car views, eye-level close-ups, renderings)
CAMERA_TEXTS = ["a photo from a highway traffic surveillance camera mounted high above the road, looking along the lanes",
                "an aerial top-down photo of a road taken from a drone",
                "a photo taken from inside a car, showing the dashboard and windshield",
                "a close-up photo of a person or an object, taken at eye level",
                "an illustration, cartoon or painting of a road"]
_CLIP = {}


def _clip():
    if not _CLIP:
        from transformers import CLIPModel, CLIPProcessor
        pth = C.MODELS / "clip_b32"
        dev = "cuda" if torch.cuda.is_available() else "cpu"
        _CLIP.update(model=CLIPModel.from_pretrained(pth).eval().to(dev), proc=CLIPProcessor.from_pretrained(pth), dev=dev)
    return _CLIP["model"], _CLIP["proc"], _CLIP["dev"]


@torch.no_grad()
def clip_feats(images, texts=("a photo",)):
    """L2-normalised CLIP ViT-B/32 image embeddings of PIL images or paths, and the softmax over `texts`."""
    model, proc, dev = _clip()
    t = proc(text=list(texts), return_tensors="pt", padding=True).to(dev)
    out, probs = [], []
    for k in range(0, len(images), 32):
        ims = [x if isinstance(x, Image.Image) else Image.open(x).convert("RGB") for x in images[k:k + 32]]
        iv = proc(images=ims, return_tensors="pt").to(dev)
        o = model(input_ids=t["input_ids"], attention_mask=t["attention_mask"], pixel_values=iv["pixel_values"])
        out.append((o.image_embeds / o.image_embeds.norm(dim=-1, keepdim=True)).float().cpu())
        probs.append(o.logits_per_image.softmax(-1).float().cpu())
    return torch.cat(out).numpy(), torch.cat(probs).numpy()


def camera_agreement(probs):
    """Share of images whose most likely description is the target camera, and its mean probability."""
    return float((probs.argmax(1) == 0).mean()), float(probs[:, 0].mean())


def c2st(a, b, seed=0):
    """Classifier two-sample test: 5-fold accuracy of a logistic regression that separates feature sets a and b
    (balanced by subsampling the larger set); 0.5 = indistinguishable."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import StratifiedKFold, cross_val_score
    rng = np.random.default_rng(seed)
    n = min(len(a), len(b))
    a, b = a[rng.permutation(len(a))[:n]], b[rng.permutation(len(b))[:n]]
    x, y = np.concatenate([a, b]), np.r_[np.zeros(n), np.ones(n)]
    acc = cross_val_score(LogisticRegression(C=1.0, max_iter=2000), x, y,
                          cv=StratifiedKFold(5, shuffle=True, random_state=seed), scoring="accuracy")
    return float(acc.mean()), float(acc.std())


def nn_sim(q, ref):
    """Cosine similarity of every query to its nearest reference (memorisation check)."""
    return (q @ ref.T).max(axis=1)


def _no_pinned_memory():
    """torch-fidelity pins host memory for its loader; page-locked memory is scarce when several jobs share a
    WSL2 host (cudaHostAlloc fails with 'CUDA error: out of memory'), so its loader runs without pinning."""
    import torch_fidelity.utils as tfu

    class NoPin(torch.utils.data.DataLoader):
        def __init__(self, *a, **k):
            k["pin_memory"] = False
            super().__init__(*a, **k)

    tfu.DataLoader = NoPin


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--set", required=True)
    a = ap.parse_args(argv)
    import torch_fidelity
    _ensure_inception()
    _no_pinned_memory()
    bbres, cat, pvar = a.set.split("/")
    res = int(bbres.rsplit("_", 1)[1])
    gen = C.ART / "gen" / a.set
    imgs = sorted(gen.glob("*.jpg"), key=lambda p: int(p.stem))
    with tempfile.TemporaryDirectory() as tmp:
        g = Path(tmp) / "gen"
        g.mkdir()
        for p in imgs:
            Image.open(p).convert("RGB").save(g / f"{p.stem}.png")
        ref = _ref_dir(cat, res, tmp)
        n = min(len(imgs), len(list(ref.iterdir())))
        m = torch_fidelity.calculate_metrics(input1=str(g), input2=str(ref), cuda=torch.cuda.is_available(),
                                             fid=True, kid=True, kid_subsets=10, kid_subset_size=min(100, n),
                                             verbose=False, samples_find_deep=False)
    cs, cs_sd = clip_score([str(p) for p in imgs], REF_TEXT[cat])
    # realism: can a linear probe on CLIP features tell generated images from held-out real frames? (0.5 = no);
    # reference: real label frames vs the held-out real frames (different videos of the same camera network)
    sp = splits(cat)
    f_gen, p_gen = clip_feats([str(p) for p in imgs], CAMERA_TEXTS)
    f_test, p_test = clip_feats([Image.fromarray(load_pair(cat, sid, res)[0]) for sid in sp["test"]], CAMERA_TEXTS)
    f_lab, _ = clip_feats([Image.fromarray(load_pair(cat, sid, res)[0]) for sid in sp["label"]])
    cam, cam_p = camera_agreement(p_gen)
    cam_ref, cam_ref_p = camera_agreement(p_test)
    acc, acc_sd = c2st(f_gen, f_test)
    acc_ref, acc_ref_sd = c2st(f_lab, f_test)
    # within the training partition: generated vs the label frames (the cameras the adapter is fitted on), with the
    # remaining real pool frames (not used by the adapter or any label branch) vs the label frames as reference
    extra = [sid for sid in sp.get("pool", []) if sid not in set(sp["label"])][:300]
    f_extra = clip_feats([Image.fromarray(load_pair(cat, sid, res)[0]) for sid in extra])[0] if len(extra) >= 20 else None
    acc_lab, acc_lab_sd = c2st(f_gen, f_lab)
    acc_lab_ref, acc_lab_ref_sd = c2st(f_extra, f_lab) if f_extra is not None else (None, None)
    mem = nn_sim(f_gen, f_lab)          # generated vs the frames the adapter was fitted on
    mem_ref = nn_sim(f_test, f_lab)     # held-out real frames vs the same frames
    rec = {"set": a.set, "n_gen": len(imgs), "n_ref": len(sp["test"]), "kid_x1000": 1000 * m["kernel_inception_distance_mean"],
           "kid_sd_x1000": 1000 * m["kernel_inception_distance_std"], "fid": m["frechet_inception_distance"],
           "clip_t": cs, "clip_t_sd": cs_sd,
           "c2st_acc": acc, "c2st_sd": acc_sd, "c2st_ref_acc": acc_ref, "c2st_ref_sd": acc_ref_sd,
           "c2st_lab_acc": acc_lab, "c2st_lab_sd": acc_lab_sd, "c2st_lab_ref_acc": acc_lab_ref, "c2st_lab_ref_sd": acc_lab_ref_sd,
           "n_pool_extra": len(extra), "camera_agree": cam, "camera_p": cam_p, "camera_agree_ref": cam_ref, "camera_p_ref": cam_ref_p,
           "nn_sim_mean": float(mem.mean()), "nn_sim_p99": float(np.percentile(mem, 99)), "nn_dup95": float((mem > 0.95).mean()),
           "nn_sim_ref_mean": float(mem_ref.mean()), "nn_sim_ref_p99": float(np.percentile(mem_ref, 99)),
           "nn_dup95_ref": float((mem_ref > 0.95).mean())}
    out = C.RESULTS / "fidelity" / f"{a.set.replace('/', '__')}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(rec, indent=1))
    print(f"[fidelity] {rec}", flush=True)


if __name__ == "__main__":
    main(sys.argv[1:])
