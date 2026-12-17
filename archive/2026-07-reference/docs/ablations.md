# Reproducing the Ablation Plan

The manuscript varies prompt source/length, sampling steps, diffusion backbone,
resolution, and generative baseline. It also calls for controlled decoder
ablations.

## Decoder modules

| Variant | Config |
|:---|:---|
| Neither DFPQ nor HRCA | `configs/ablation/decoder-baseline.yaml` |
| DFPQ only | `configs/ablation/decoder-dfpq.yaml` |
| HRCA only | `configs/ablation/decoder-hrca.yaml` |
| Full DFPQ + HRCA | `configs/decoder.yaml` |

For a defensible comparison, reuse the same generated image, prompt, seed,
denoising trajectory, tapped features, and target mask across all four variants.

## Prompt length

| Content words | Config |
|---:|:---|
| 10 | `configs/ablation/prompt-10.yaml` |
| 15 | `configs/ablation/prompt-15.yaml` |
| 20 | `configs/ablation/prompt-20.yaml` |

The manuscript reports the 15-word setting as the best tested value.

## Sampling steps

| Steps | Config |
|---:|:---|
| 40 | `configs/ablation/steps-40.yaml` |
| 60 | `configs/ablation/steps-60.yaml` |
| 100 | `configs/ablation/steps-100.yaml` |

The manuscript selects 60 steps.

## Reporting

For each principal comparison:

1. repeat over independently recorded seeds;
2. report mean and sample standard deviation;
3. use paired tests when the same inputs are reused;
4. report corrected p-values when comparing multiple metrics;
5. add boundary F-score or contour distance for thin cracks and small debris.
