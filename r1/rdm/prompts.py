"""Prompt pipeline (ChatGPT5-Road design, instantiated with an open LLM) and its ablations.

Conditions for the component study (E3), all from the same brief requests:
  brief       the request itself, no language model
  llm         the LLM rewrites the request freely (no schema, no knowledge)
  llm_schema  least-to-most four-field schema (anomaly, resolution, category, style); the four fields replace the
              object phrase of the request, whose camera phrase is kept verbatim (viewpoint lock); format check:
              all fields present, 3-24 content words in the fields, no other viewpoint and no resolution token;
              up to three attempts, then the request itself
  llm_know    free rewrite with the top-3 retrieved knowledge snippets
  full        schema + knowledge = the RoadDM prompt pipeline
LLM: Qwen2.5-7B-Instruct (Q4_K_M, llama.cpp server), temperature 0.7, top-p 0.9, fixed seeds.
Retrieval: TF-IDF cosine over the category snippets of prompts/kb.json.
Output: prompts/<cat>_<cond>.json with the prompts and full provenance.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
KB = json.loads((ROOT / "prompts" / "kb.json").read_text())

# v4 camera wording, chosen by the viewpoint probe (template T3 of rdm/probe_prompts.py): every request states the
# camera of the target domain, an elevated highway surveillance (gantry / ITS pole) camera looking along the lanes.
# Words such as "overhead" or "from above" are avoided because SD 2.1 renders them as nadir drone views.
VIEW_PRE = "highway traffic camera image, high-angle view along a multi-lane expressway"
VIEW_POST = "cars in the distance"
VIEW = VIEW_PRE + ", {o}, " + VIEW_POST
REQUESTS = {
    "thrown": [VIEW.format(o=o) for o in (
               "a cardboard box lying in a lane", "a car tyre lying in a lane", "a plastic bag lying in a lane",
               "scattered cargo lying in a lane", "a piece of a car bumper lying in a lane", "a barrel lying in a lane",
               "wooden boards fallen in a lane", "stones scattered in a lane")],
    "pedestrian": [VIEW.format(o=o) for o in (
                   "a person walking in a lane", "a pedestrian crossing the lanes",
                   "a person standing on the hard shoulder", "a road worker in a high-visibility vest standing in a lane",
                   "a driver standing next to a stopped car", "people standing in a lane after a crash",
                   "a person walking along the guardrail", "a firefighter standing in a lane")],
}
CATEGORY_NAME = {"thrown": "thrown object", "pedestrian": "pedestrian on the highway"}
SYSTEM = ("You write prompts for a text-to-image diffusion model that generates training images of highway anomalies. "
          "Answer with the requested text only, no quotes and no explanations.")
SCHEMA = ("Fill these four fields, one per line, and write nothing else:\n"
          "ANOMALY: <what the anomaly looks like: its appearance, size, and position on the road>\n"
          "RESOLUTION: <an image-quality descriptor such as sharp or highly detailed, without resolution numbers>\n"
          "CATEGORY: <the highway anomaly category>\n"
          "STYLE: <photographic style of the surveillance footage, such as the lighting, the weather, or the time of day>")
FIELDS = ("ANOMALY", "RESOLUTION", "CATEGORY", "STYLE")
STOP = set("a an the of on in at to with and or for from by is are be as its this that these those into onto along".split())


def retrieve(cat: str, query: str, k: int = 3):
    from sklearn.feature_extraction.text import TfidfVectorizer
    docs = [s for s, _ in KB[cat]] + [s for s, _ in KB["generic"]]
    vec = TfidfVectorizer(stop_words="english").fit(docs + [query])
    sims = (vec.transform([query]) @ vec.transform(docs).T).toarray()[0]
    order = sorted(range(len(docs)), key=lambda i: (-sims[i], i))[:k]
    return [docs[i] for i in order]


def chat(url: str, user: str, seed: int, max_tokens: int = 160) -> str:
    body = {"messages": [{"role": "system", "content": SYSTEM}, {"role": "user", "content": user}],
            "temperature": 0.7, "top_p": 0.9, "seed": seed, "max_tokens": max_tokens}
    req = urllib.request.Request(url.rstrip("/") + "/v1/chat/completions", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=600) as r:
        return json.loads(r.read())["choices"][0]["message"]["content"].strip()


def clean(line: str) -> str:
    line = re.sub(r"^(prompt|text-to-image prompt)\s*[:：-]\s*", "", line.strip(), flags=re.I)
    return line.strip().strip('"').strip("'").strip()


def parse_schema(txt: str):
    f = {}
    for key in FIELDS + ("PROMPT",):
        m = re.search(rf"^\s*\**{key}\**\s*[:：]\s*(.+)$", txt, flags=re.M | re.I)
        if m:
            f[key] = clean(m.group(1))
    return f


def content_words(p: str) -> int:
    return sum(1 for w in re.findall(r"[A-Za-z0-9']+", p) if w.lower() not in STOP)


CAMERA_OK = ("surveillance", "cctv", "traffic camera", "gantry")
CAMERA_BAD = ("aerial", "drone", "bird", "satellite", "dashcam", "dash cam", "top-down", "top down", "top view", "overhead",
              "from above", "nadir")
RES_TOKENS = re.compile(r"\b(\d+\s?k|\d{3,4}\s?p|u?hd|ultra[- ]hd|high[- ]definition|8k|4k)\b", re.I)


def has_camera(p: str) -> bool:
    return any(k in p.lower() for k in CAMERA_OK)


def no_conflict(p: str) -> bool:
    """No other viewpoint and no resolution token (tokens such as '4k' are rendered as text by the diffusion models)."""
    return not any(k in p.lower() for k in CAMERA_BAD) and not RES_TOKENS.search(p)


def keeps_camera(p: str) -> bool:
    return has_camera(p) and no_conflict(p)


def assemble(f: dict) -> str:
    """Least-to-most sentence [anomaly], [resolution], [category], [style] in the place of the object phrase of the
    request; the camera phrase of the request is kept verbatim (viewpoint lock)."""
    parts = []
    for k in FIELDS:
        v = f[k].strip().rstrip(".").strip()
        v = re.sub(rf",?\s*{VIEW_POST}\b", "", v, flags=re.I).strip(" ,")   # the frame adds it once
        parts.append(v[:1].lower() + v[1:])
    return f"{VIEW_PRE}, {', '.join(p for p in parts if p)}, {VIEW_POST}"




def make(cat: str, cond: str, url: str, per_request: int = 5):
    out, prov = [], []
    for ri, req in enumerate(REQUESTS[cat]):
        for j in range(per_request):
            seed = int(hashlib.md5(f"{cat}|{req}|{j}|{cond}".encode()).hexdigest()[:8], 16)
            know = retrieve(cat, req) if cond in ("llm_know", "full") else []
            if cond == "brief":
                p, raw, tries = req, req, 0
            else:
                kb_txt = ("Domain knowledge:\n" + "\n".join(f"- {s}" for s in know) + "\n") if know else ""
                if cond in ("llm_schema", "full"):
                    user = f"{kb_txt}Request: {req}\nCategory hint: {CATEGORY_NAME[cat]}\n{SCHEMA}"
                else:
                    user = f"{kb_txt}Request: {req}\nWrite one text-to-image prompt for this request."
                p, raw, tries = None, "", 0
                for tries in range(1, 4):
                    raw = chat(url, user, seed + tries)
                    if cond in ("llm_schema", "full"):
                        f = parse_schema(raw)
                        if all(f.get(k) for k in FIELDS):
                            body = " ".join(f[k] for k in FIELDS)
                            if 3 <= content_words(body) <= 24 and no_conflict(body):
                                p = assemble(f)
                                break
                    else:
                        lines = [clean(x) for x in raw.splitlines() if clean(x)]
                        if lines:
                            p = lines[0]
                            break
                if p is None:
                    p = req
            out.append(p)
            prov.append({"request": req, "cond": cond, "seed": seed, "tries": tries, "knowledge": know, "raw": raw,
                         "prompt": p, "content_words": content_words(p)})
            print(f"[{cat}/{cond}] {len(out)}: {p}", flush=True)
    return out, prov


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:8099")
    ap.add_argument("--cats", nargs="+", default=list(REQUESTS))
    ap.add_argument("--conds", nargs="+", default=["brief", "llm", "llm_schema", "llm_know", "full"])
    ap.add_argument("--per-request", type=int, default=5)
    a = ap.parse_args(argv)
    for cat in a.cats:
        for cond in a.conds:
            dst = ROOT / "prompts" / f"{cat}_{cond}.json"
            if dst.exists():
                print(f"[skip] {dst.name}")
                continue
            ps, prov = make(cat, cond, a.url, a.per_request)
            cw = [x["content_words"] for x in prov]
            dst.write_text(json.dumps({"category": cat, "condition": cond, "llm": "Qwen2.5-7B-Instruct Q4_K_M (llama.cpp)",
                                       "n": len(ps), "mean_content_words": sum(cw) / len(cw), "prompts": ps,
                                       "provenance": prov}, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main(sys.argv[1:])
