# Paper-to-Code Mapping

This document separates direct manuscript statements from implementation choices.

| Paper item | Location | Repository |
|:---|:---|:---|
| SD 2.1 for 512/768, SDXL 1.0 for 1024 | Sec. 3.1, Algorithms 1-2 | `roaddm/router.py` |
| Four-field structured prompt | Sec. 3.2, Fig. 2 | `roaddm/prompts.py` |
| Frozen multi-scale U-Net features | Sec. 3.3.1, Eq. 4 | `roaddm/features.py` |
| Pixel decoder + transformer queries | Sec. 3.3.2, Fig. 3 | `roaddm/decoder.py` |
| DFPQ | Eq. 5 | `DynamicFocusAwarePositionalQuery` |
| HRCA top-k attention | Eq. 6 | `HighResolutionCrossAttention` |
| Dice + BCE + CE | Eqs. 7-10 | `RoadDMLoss` |
| Decoder training loop | Algorithm 1 | `roaddm_train.py` |
| Inference planning | Algorithm 2 | `roaddm_generate.py`, `RoadDMPipeline.plan()` |
| PA, F1, AP, IoU | Sec. 4.2 | `roaddm/metrics.py` |

## Approximations

The manuscript does not disclose tensor channel counts or exact U-Net module
names used for all feature taps. The reference decoder therefore accepts
configurable `in_channels` and a generic feature bundle.

The paper diagram shows nine transformer decoder blocks. The paper config uses
nine; CPU smoke tests use fewer blocks for speed.

The prompt code implements the disclosed schema deterministically. It does not
claim to reproduce private retrieval sources or a hidden ChatGPT session.

## Not implemented as a claim of reproduction

- author-trained Road-Decoder checkpoint;
- exact filtered source subsets;
- exact downstream architecture and split;
- completed repeated-run statistics;
- exact feature taps and attention processor patches;
- official prompt knowledge base.
