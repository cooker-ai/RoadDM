# RoadDM: Multi-resolution Highway Anomaly Synthesis with Text-Guided Diffusion and Mask Decoding

Code, prompts, and per-run results of the manuscript *RoadDM: Multi-resolution Highway Anomaly Synthesis with
Text-Guided Diffusion and Mask Decoding* (Pattern Recognition, manuscript PR-D-26-13777, first revision).

RoadDM synthesizes highway anomaly images at 512², 768², and 1024² together with pixel masks of the anomaly.
A resolution-aware router selects the diffusion branch for the requested scale (Stable Diffusion 2.1 for 512² and 768²,
SDXL 1.0 for 1024²), the ChatGPT5-Road prompt pipeline turns brief requests into standardized scene descriptions with
retrieved domain knowledge, and the Road-Decoder predicts masks from frozen diffusion features with dynamic focus-aware
positional queries (DFPQ) and high-resolution cross-attention (HRCA).

This repository releases the controlled evaluation of the revised manuscript (Section 5.6: Tables 9 and 10, Figures 6 and 12),
which repeats the main comparisons on public highway-surveillance recordings with reference masks and three seeds.
In this release, the ChatGPT5-Road pipeline is implemented in `r1/rdm/prompts.py` (named RoadPrompt in the code) and
is executed with the open-weight Qwen2.5-7B-Instruct so that every prompt can be regenerated, and the utility
experiments sample the routed backbones with a low-rank adapter fitted on the labeled frames (`r1/rdm/adapt.py`).

| Revised manuscript | Produced by |
|---|---|
| Table 9 (mask quality, DFPQ/HRCA ablation, label branches) | `r1/aggregated/tables/tab_masks.tex` |
| Table 10 (backbone, resolution, routing; time and memory) | `r1/aggregated/tables/tab_e2.tex` (costs: `tab_cost.tex`) |
| Figure 6 (masks of the label branches on real test frames) | `r1/tools/make_figures.py` -> `fig6.pdf` |
| Figure 12 (statistics: per-image IoU, label-branch radar, downstream utility, prompt components, sampling steps, tap timestep) | `r1/tools/make_fig12.py` -> `fig12.pdf`; panels (c) and (d) also as tables `r1/aggregated/tables/tab_e0.tex` and `tab_e3.tex` |
| Every number quoted in Section 5.6 | `r1/aggregated/facts.json` |

## Contents

| Folder | Content |
|---|---|
| [`r1/`](r1/) | The code, prompts, knowledge base, job plan, split manifests, per-run results and logs, and the scripts that produce Tables 9 and 10 and Figures 6 and 12 of the revised manuscript. Start with [`r1/README.md`](r1/README.md). |
| [`archive/2026-07-reference/`](archive/2026-07-reference/) | An earlier reference implementation written from the first manuscript. It is superseded by `r1/` and kept only for the record; no result of the revised manuscript uses it. |

## Data

All quantitative results use public datasets recorded by highway surveillance cameras:

* **Thrown objects** - RAOD (Xu et al., IEEE Access 2024): frames from the cameras of an intelligent transportation
  system. The public release provides human bounding boxes; masks are obtained with box-prompted SAM ViT-H by
  `r1/rdm/prep_v3.py`.
* **Pedestrians** - TUMTraf-Accid3nD (Zimmer et al., ICCV Workshops 2025): cameras on two gantry bridges of the A9 motorway.

No frame of either dataset is redistributed in this repository; download the data from the providers under their
licenses. The frame
lists and split manifests in `r1/data_v3/` and `r1/results/data/` select the exact frames used in the paper. The domain
adapters are fitted on these frames and are re-fitted by `r1/rdm/adapt.py` instead of being redistributed.

## Reproducing the tables

```bash
cd r1
bash setup/setup_env.sh            # Python environment pinned in setup/requirements.lock
python setup/fetch.py              # model weights listed in setup/manifest_models.json
python tools/make_jobs.py          # the job plan of the paper (jobs/jobs.json)
python -m rdm.aggregate results aggregated prompts   # every table and measured value, identical to aggregated/
```

Each job of `jobs/jobs.json` is one command (generation, labeling, decoder training, downstream training, fidelity
and realism checks); `results/` holds the record of every run used in the paper, including seeds, settings, and
timings.

## Citation

```bibtex
@article{zhang2026roaddm,
  title   = {RoadDM: Multi-resolution Highway Anomaly Synthesis with Text-Guided Diffusion and Mask Decoding},
  author  = {Zhang, Jianqi and Yang, Xu and Feng, Yanli and Wang, Yingjie and Wang, Wei and Fan, Taibo and Wang, Hainian},
  journal = {Pattern Recognition},
  note    = {Under review},
  year    = {2026}
}
```

## License

Code: MIT (see [LICENSE](LICENSE)). The datasets and pre-trained models keep the licenses of their providers
(see [`THIRD_PARTY.md`](THIRD_PARTY.md)).
