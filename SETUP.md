# Setup

RoadDM can be used in two modes:

1. **Lightweight reference package** - CPU-testable router, prompt builder,
   DFPQ, HRCA, decoder, losses, metrics, and dry-run planning.
2. **DatasetDM overlay** - clone the public DatasetDM repository and copy the
   RoadDM additions on top without patching upstream source files.

## Recommended lightweight installation

```bash
git clone https://github.com/cooker-ai/RoadDM.git
cd RoadDM

conda create -n roaddm -y python=3.11
conda activate roaddm
pip install -e ".[dev]"
pytest -q
```

Optional Diffusers support:

```bash
pip install -e ".[diffusion,dev]"
```

## One-command DatasetDM integration

```bash
bash build_with_datasetdm.sh
```

This produces `./RoadDM-build/`, containing the DatasetDM tree plus the RoadDM
package, configs, docs, figures, tests, and entry points.

```bash
cd RoadDM-build
pip install -e ".[dev]"
```

DatasetDM historically pins older PyTorch/Diffusers versions. For actual
experiments, create a dedicated environment and reconcile versions deliberately;
do not mix old modified Diffusers code and a recent package silently.

## Model weights

Model weights are not bundled. Configure model identifiers in
`configs/roaddm-*.yaml` and comply with each checkpoint's license/access terms.

The paper specifies model families, not every downloadable checkpoint identifier.
The IDs in this repository are practical defaults and remain configurable.

## Training scope

`roaddm_train.py --smoke-test` validates the disclosed Road-Decoder/loss path
with synthetic tensors. Full paper reproduction requires:

- filtered real image/mask subsets;
- exact feature and attention tap locations;
- a frozen SD 2.1/SDXL extraction path;
- trained decoder weights;
- downstream model and test split;
- repeated seeds and uncertainty reporting.
