# RoadDM: Multi-resolution Highway Anomaly Synthesis with Text-Guided Diffusion and Mask Decoding

Code, prompts, and per-run results of the manuscript *RoadDM: Multi-resolution Highway Anomaly Synthesis with
Text-Guided Diffusion and Mask Decoding* (Pattern Recognition, manuscript PR-D-26-13777, first revision).

RoadDM synthesizes highway surveillance images at 512², 768², and 1024² together with pixel masks of the anomaly.
A resolution-aware router selects the diffusion branch pre-trained at the requested scale (Stable Diffusion 2.1-base,
Stable Diffusion 2.1, SDXL 1.0), a low-rank domain adapter fitted on the labeled frames adapts each branch to the
target cameras, RoadPrompt turns brief requests into standardized scene descriptions with retrieved domain knowledge,
and the Road-Decoder predicts masks from frozen diffusion features with dynamic focus-aware positional queries (DFPQ)
and high-resolution cross-attention (HRCA).

## Contents

| Folder | Content |
|---|---|
| [`r1/`](r1/) | The code, prompts, knowledge base, job plan, split manifests, per-run results and logs, and the scripts that produce every table and result figure of the revised manuscript. Start with [`r1/README.md`](r1/README.md). |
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
