# Reproducibility and Claim Boundaries

## What the manuscript discloses

- routing families for three resolutions;
- seven quantitative categories;
- prompt schema and representative examples;
- Road-Decoder concept with DFPQ and HRCA;
- Dice/BCE/CE objective;
- approximate 5,000 decoder iterations and learning rate `1e-4`;
- selected prompt length and sampling steps;
- reported downstream tables and qualitative figures.

## What is still needed for a bit-exact reproduction

- exact train/validation/test manifests after highway filtering;
- all preprocessing and augmentation settings;
- exact SD 2.1 checkpoint variant and scheduler settings per resolution;
- exact feature-tap module names, timesteps, and aggregation rules;
- attention processor implementation;
- Road-Decoder channel dimensions, initialization details, and checkpoint;
- downstream segmentation architecture and test split;
- actual repeated-run means, standard deviations, and corrected significance;
- quantitative DFPQ-only, HRCA-only, neither, and full comparisons.

## Repository policy

Reported manuscript values are labeled as transcribed results. Tests validate
software behavior and tensor contracts, not scientific reproduction.

Any future empirical result should include:

- Git commit;
- config file;
- dataset manifest hash;
- model checkpoint hash;
- prompt and seed log;
- hardware/software environment;
- mean, standard deviation, and per-run scores.
