# Integration - how RoadDM plugs into a diffusion data-generation stack

RoadDM keeps the paper-specific additions independent from the optional
DatasetDM base.

## 1. Resolution router

```python
from roaddm.router import route_resolution

branch = route_resolution(1024)
print(branch.family)  # SDXL 1.0 Base
```

## 2. Structured prompts

```python
from roaddm.prompts import PromptRequest, build_structured_prompt

request = PromptRequest(
    request="a broken traffic cone near the lane center",
    category="traffic_cones",
    resolution=768,
)
prompt = build_structured_prompt(request)
```

The prompt is validated to contain description, resolution, category, and style.

## 3. Feature capture

`roaddm.features.FeatureCollector` installs ordinary forward hooks on named
modules. Exact module names depend on the selected Diffusers/DatasetDM version
and must be verified for the intended checkpoint.

A normalized feature bundle is:

```python
{
    "features": [p2, p3, p4],          # B,C,H,W tensors
    "attention_maps": attention,       # B,T,H,W or None
}
```

## 4. Road-Decoder

```python
from roaddm.decoder import RoadDecoder

decoder = RoadDecoder(
    in_channels=[320, 640, 1280],
    hidden_dim=256,
    num_queries=100,
    num_classes=7,
    num_layers=9,
    use_dfpq=True,
    use_hrca=True,
)
outputs = decoder(features, attention_maps)
```

## 5. Training objective

```python
from roaddm.losses import RoadDMLoss

criterion = RoadDMLoss(dice_weight=1.0, bce_weight=1.0, ce_weight=1.0)
losses = criterion(outputs, target_masks, target_classes)
losses["loss"].backward()
```

## Important boundary

The decoder predicts masks from frozen diffusion representations. It does not
modify the generated image. Decoder ablations should hold prompts, seeds,
denoising trajectories, feature tensors, and target masks fixed.
