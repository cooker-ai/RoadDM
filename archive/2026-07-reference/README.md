# RoadDM: Multi-resolution Highway Anomaly Dataset Synthesis with Text-Guided Diffusion and Focus-Aware Mask Decoding

<p align="center">
  <a href="#"><img src="https://img.shields.io/badge/Paper-manuscript-b31b1b.svg" alt="Paper"></a>
  <a href="#"><img src="https://img.shields.io/badge/arXiv-coming%20soon-b31b1b.svg" alt="arXiv"></a>
  <a href="https://www.python.org/"><img src="https://img.shields.io/badge/python-3.10%2B-g" alt="Python"></a>
  <a href="https://pytorch.org/"><img src="https://img.shields.io/badge/pytorch-2.1%2B-blue.svg" alt="PyTorch"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-green.svg" alt="License"></a>
</p>

Paper-aligned reference implementation of **"RoadDM: Multi-resolution Highway
Anomaly Dataset Synthesis with Text-Guided Diffusion and Focus-Aware Mask
Decoding"**.

> **Status.** This repository is an **unofficial, manuscript-derived reference
> implementation**, not an official release from the paper authors. It provides
> readable implementations of the disclosed routing, prompt, DFPQ, HRCA,
> Road-Decoder, loss, metric, and experiment-planning logic. It does not include
> the authors' filtered datasets, checkpoints, exact feature-tap locations,
> hidden preprocessing rules, or unreleased experimental code.

> This repository follows the compact academic-code paradigm of HFA-Mamba:
> manuscript figures, results-first documentation, a small additive overlay,
> self-contained core modules, ablation configs, unit tests, and a one-command
> upstream integrator. The optional base is
> [DatasetDM](https://github.com/showlab/DatasetDM). RoadDM additions are kept
> separate so no upstream source file must be patched.

[中文说明](README_zh-CN.md) · [Setup](SETUP.md) ·
[Paper-to-code map](docs/paper_to_code.md) ·
[Reproducibility limits](docs/reproducibility.md)

---

## News

- **2026-07**: HFA-Mamba-style repository layout, reference modules, figures,
  configs, tests, and DatasetDM overlay script prepared.
- `Coming soon`: official data splits, decoder checkpoints, and author-verified
  feature-tap configuration, if released by the paper authors.

---

## Abstract

Highway anomaly perception is limited by rare safety-critical events, long-tailed
category distributions, and expensive pixel annotation. RoadDM describes a
text-guided framework that synthesizes highway scenes and paired masks at three
resolutions. A deterministic router assigns `512x512` and `768x768` generation
to Stable Diffusion 2.1, and `1024x1024` generation to SDXL 1.0 Base.
ChatGPT5-Road is presented as a structured prompt-generation pipeline rather
than a separately trained language model. A Road-Decoder consumes multi-scale
diffusion features and text-image cross-attention maps, using Dynamic
Focus-aware Positional Query (DFPQ) and High-Resolution Cross-Attention (HRCA)
to recover scale-varying anomaly masks.

The manuscript evaluates seven quantitative anomaly categories: pavement
potholes, pavement cracks, stones, traffic cones, traffic accidents, thrown
objects, and fog. It reports the best tested prompt length near 15 content words
and the best tested sampler setting at 60 steps.

---

## Highlights

- **Resolution-aware diffusion routing.** SD 2.1 for `512`/`768`; SDXL 1.0 Base
  for `1024`.
- **Structured highway prompts.** Deterministic schema:
  scene/anomaly description, resolution, category, and image style.
- **Focus-aware mask decoding.** Multi-scale feature fusion, learnable object
  queries, DFPQ, top-k HRCA, mask head, and category head.
- **Paired image-mask design.** The anomaly and road context are generated in
  one diffusion process; the decoder extracts annotations from the same frozen
  representation.
- **Reproducibility-first scaffold.** Paper claims and executable reference code
  are separated explicitly; reported manuscript values are not presented as
  reproduced measurements.

---

## Overview

> Four key manuscript figures are exported to [`asserts/`](asserts/), matching
> the figure-first layout of HFA-Mamba.

**Overall architecture (Fig. 1)** - frozen multi-resolution diffusion branches,
feature/attention extraction, and paired mask decoding.

<p align="center"><img src="asserts/architecture.png" width="94%"></p>

| **Structured prompt workflow (Fig. 2)** | **Road-Decoder (Fig. 3)** |
|:---:|:---:|
| <img src="asserts/prompt_pipeline.png" width="100%"> | <img src="asserts/decoder.png" width="100%"> |

**Qualitative comparisons (Figs. 7-8)** - before/after anomaly scenes and
comparison with Pix2Pix, VQ-VAE, CycleGAN, and LoRA-based synthesis.

<p align="center"><img src="asserts/qualitative.png" width="94%"></p>

---

## Main Results Reported in the Manuscript

> The values below are transcribed from the supplied manuscript. They have
> **not** been rerun by this repository. The paper itself notes missing
> repeated-run statistics and incomplete quantitative DFPQ/HRCA ablation.

### Downstream utility (selected rows from Table 3)

| Training set | Images | Size | Pixel Accuracy | F1 | AP | IoU |
|:---|---:|:---:|---:|---:|---:|---:|
| Baseline-FT-AED | 2,564 real | - | 76.06 | 75.25 | 74.65 | 78.32 |
| RoadDM-1024-F | 2,564 synthetic | 1024 | 78.25 | 76.86 | 75.96 | 79.53 |
| Baseline-TU-DAT | 4,159 real | - | 78.64 | 76.37 | 76.06 | 80.76 |
| RoadDM-1024-T | 4,159 synthetic | 1024 | 80.53 | 78.82 | 77.81 | 81.48 |
| RoadDM-512+768+1024 | 41,219 synthetic | mixed | **86.24** | **85.18** | **82.31** | **86.37** |

The largest matched-size gains reported are `+2.19` percentage points in pixel
accuracy and `+2.45` percentage points in F1.

### Backbone routing (selected from Table 7)

| Resolution | Selected family | Reported rationale |
|:---:|:---|:---|
| 512x512 | Stable Diffusion 2.1 | strongest tested lower-resolution branch |
| 768x768 | Stable Diffusion 2.1 | strongest tested lower-resolution branch |
| 1024x1024 | SDXL 1.0 Base | best tested 1024 branch; refiner not selected |

### Ablation defaults

| Factor | Default in this repo | Manuscript result |
|:---|:---:|:---|
| Prompt content-word budget | `15` | best tested prompt length |
| Inference sampling steps | `60` | best tested FID/PSNR and downstream setting |
| Decoder blocks | `9` in paper config | architecture diagram states Transformer Decoder x9 |
| Loss | Dice + BCE + CE | Eqs. 7-10 |

Full reproduction notes: [docs/ablations.md](docs/ablations.md).

---

## Getting Started

### 1. Installation

Lightweight reference modules and tests:

```bash
git clone https://github.com/cooker-ai/RoadDM.git
cd RoadDM

conda create -n roaddm -y python=3.11
conda activate roaddm
pip install -e ".[dev]"
```

Optional image-generation dependencies:

```bash
pip install -e ".[diffusion,dev]"
```

No model weights are bundled. Accept the applicable model terms before
downloading Stable Diffusion or SDXL checkpoints.

For a DatasetDM-based complete tree:

```bash
bash build_with_datasetdm.sh
cd RoadDM-build
pip install -e ".[dev]"
```

Details: **[SETUP.md](SETUP.md)**.

### 2. Data Preparation

Prepare real image/mask pairs for the seven categories and create a JSONL
manifest:

```json
{"image":"data/images/0001.jpg","mask":"data/masks/0001.png","prompt":"...","category":"pavement_pothole","resolution":512}
```

See [docs/data_process.md](docs/data_process.md).

### 3. Inspect routing and prompt construction

```bash
python roaddm_generate.py \
  --request "a broken traffic cone near the lane center" \
  --category traffic_cones \
  --resolution 768 \
  --plan-only
```

Expected routing:

```text
768 -> Stable Diffusion 2.1
```

### 4. CPU decoder smoke training

```bash
python roaddm_train.py \
  --config configs/decoder.yaml \
  --smoke-test \
  --steps 2
```

This runs the disclosed decoder/loss path with synthetic tensors. It does not
claim to reproduce the manuscript training run.

### 5. Optional image generation

```bash
python roaddm_generate.py \
  --request "a shallow alligator-cracked pothole on an asphalt lane" \
  --category pavement_pothole \
  --resolution 1024 \
  --steps 60 \
  --generate-image \
  --output outputs/pothole.png
```

The reference generator produces an image. Paired mask generation additionally
requires trained Road-Decoder weights and correctly tapped U-Net
features/attention maps; see [docs/integration.md](docs/integration.md).

### 6. Evaluation

```bash
python roaddm_evaluate.py --demo
pytest -q
```

---

## Project Structure

This repository is an **overlay/reference package**, analogous to the uploaded
HFA-Mamba project. `build_with_datasetdm.sh` can combine it with DatasetDM
without patching DatasetDM logic.

```text
RoadDM/
|--- README.md / README_zh-CN.md / SETUP.md / LICENSE / pyproject.toml
|--- build_with_datasetdm.sh             # DatasetDM clone + RoadDM overlay
|--- roaddm_train.py                     # Algorithm 1-style decoder smoke/train entry
|--- roaddm_generate.py                  # Algorithm 2-style routing/prompt/image entry
|--- roaddm_evaluate.py                  # PA/F1/AP/IoU evaluation
|--- asserts/                            # 4 manuscript figures
|--- model/diffusers/README.md           # upstream Diffusers placeholder
|--- docs/
|    |--- integration.md
|    |--- data_process.md
|    |--- ablations.md
|    |--- paper_to_code.md
|    |--- reproducibility.md
|--- configs/
|    |--- roaddm-{512,768,1024,multi}.yaml
|    |--- decoder.yaml
|    |--- ablation/
|--- roaddm/
|    |--- router.py                      # [core] resolution router
|    |--- prompts.py                     # [core] structured prompts
|    |--- attention.py                   # [core] DFPQ + top-k HRCA
|    |--- decoder.py                     # [core] Road-Decoder
|    |--- losses.py                      # [core] Dice/BCE/CE
|    |--- metrics.py                     # [core] PA/F1/AP/IoU
|    |--- features.py                    # generic frozen-feature hooks
|    |--- pipeline.py                    # planning + optional Diffusers image path
|--- examples/prompts.jsonl
|--- tests/                              # unit tests for the disclosed components
|--- scripts/publish_to_github.sh
```

`[core]` modules depend only on PyTorch/NumPy and are independently testable.

---

## Paper-to-Code Mapping

| Manuscript component | Reference implementation |
|:---|:---|
| Resolution-aware routing | `roaddm/router.py` |
| ChatGPT5-Road schema | `roaddm/prompts.py` |
| Frozen feature capture | `roaddm/features.py` |
| Multi-scale fusion | `RoadDecoder._fuse_features()` |
| DFPQ, Eq. 5 | `DynamicFocusAwarePositionalQuery` |
| HRCA, Eq. 6 | `HighResolutionCrossAttention` |
| Dice/BCE/CE, Eqs. 7-10 | `roaddm/losses.py` |
| Algorithm 1 scaffold | `roaddm_train.py` |
| Algorithm 2 scaffold | `roaddm_generate.py` |
| PA/F1/AP/IoU | `roaddm/metrics.py`, `roaddm_evaluate.py` |

Expanded mapping: [docs/paper_to_code.md](docs/paper_to_code.md).

---

## FAQ

**Is this the official RoadDM implementation?**  
No. It is a transparent, paper-derived reference scaffold.

**Does `ChatGPT5-Road` mean a separately fine-tuned model?**  
The manuscript describes a structured prompt pipeline with knowledge
augmentation, not a newly trained language model. This repository implements the
deterministic schema and validation layer.

**Can the lightweight tests run without CUDA or Diffusers?**  
Yes. Routing, prompts, DFPQ, HRCA, decoder, loss, and metric tests are CPU-only.

**Why not claim the paper metrics are reproduced?**  
The manuscript does not fully disclose filtered splits, trained decoder weights,
feature-tap locations, all seeds, or completed uncertainty estimates.

---

## Acknowledgement

RoadDM builds conceptually on diffusion models, DatasetDM, Mask2Former-style
decoding, and Dynamic Focus-aware Positional Queries. This repository also
adopts the compact documentation and overlay organization demonstrated by
HFA-Mamba. Please cite and respect the licenses of all upstream projects.

---

## Citation

```bibtex
@article{zhang2026roaddm,
  title   = {RoadDM: Multi-resolution Highway Anomaly Dataset Synthesis with
             Text-Guided Diffusion and Focus-Aware Mask Decoding},
  author  = {Zhang, Jianqi and Yang, Xu and Wang, Wei and Fan, Taibo and Wang, Hainian},
  year    = {2026},
  note    = {Manuscript supplied as main.pdf}
}
```

## Repository URL

```text
https://github.com/cooker-ai/RoadDM
```

## License

Original reference code: MIT. Manuscript figures and third-party components keep
their respective rights and licenses.
