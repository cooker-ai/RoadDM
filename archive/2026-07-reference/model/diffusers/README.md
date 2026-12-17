# Diffusers placeholder

RoadDM does not vendor or modify a complete Diffusers tree.

For the lightweight package, install the optional dependency:

```bash
pip install -e ".[diffusion]"
```

For DatasetDM integration, `build_with_datasetdm.sh` obtains the upstream tree.
DatasetDM historically used modified/older Diffusers code, so pin and inspect the
exact version before attempting paper-scale experiments.
