# Third-party data and models

The code in `r1/` uses the following third-party resources. They are not covered by the MIT license of this
repository and keep the licenses and terms of use of their providers.

## Datasets (not redistributed)

| Dataset | Used for | How to obtain |
|---|---|---|
| RAOD (Xu et al., IEEE Access, 2024) | thrown objects: frames and human bounding boxes | from the dataset authors; `r1/data_v3/thrown/` lists the frames used |
| TUMTraf-Accid3nD (Zimmer et al., ICCV Workshops, 2025) | pedestrians: frames and pedestrian polygons | from the dataset authors; `r1/rdm/rangezip.py` transfers only the frames listed in `r1/data_v3/pedestrian/` |

Only frame identifiers, selection rules, split manifests, and results computed on the frames are released.

## Pre-trained models (downloaded by `r1/setup/fetch.py`, files pinned in `r1/setup/manifest_models.json`)

| Model | Role in RoadDM | License |
|---|---|---|
| Stable Diffusion 2.1-base and Stable Diffusion 2.1 (`sd2-community` copies of the Stability AI checkpoints) | 512² and 768² branches | CreativeML Open RAIL++-M |
| SDXL 1.0 base (`stabilityai/stable-diffusion-xl-base-1.0`) | 1024² branch | CreativeML Open RAIL++-M |
| SDXL VAE FP16 fix (`madebyollin/sdxl-vae-fp16-fix`) | FP16-stable SDXL VAE | see the model card |
| SAM ViT-H (`facebook/sam-vit-huge`) | masks from the RAOD boxes | Apache-2.0 |
| CLIP ViT-B/32 (`openai/clip-vit-base-patch32`) | CLIP score, camera agreement, C2ST, nearest neighbors | MIT |
| ResNet-34 ImageNet weights (`smp-hub/resnet34.imagenet`) | encoder of the downstream U-Net | see the model card |
| Inception-v3 weights of `torch-fidelity` | KID and FID | see `torch-fidelity` |
| Qwen2.5-7B-Instruct (4-bit, served by llama.cpp) | language model of RoadPrompt | Apache-2.0 |

The Stable Diffusion checkpoints are subject to the use restrictions of the CreativeML Open RAIL++-M license.
