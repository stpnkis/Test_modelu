# SimpleNet

Reimplementation of the idea of SimpleNet (Liu et al., CVPR 2023,
[official code](https://github.com/DonaldRR/SimpleNet)).

> This version differs from the published method and does not represent it. It is kept
> unchanged so that the reference results stay reproducible, and will be replaced
> separately.

```bash
python benchmark/run.py --dataset bottle --model simplenet
```

## Method

1. A frozen WideResNet-50-2 (torchvision, `IMAGENET1K_V1`) extracts features of
   `layer2` and `layer3` (1536 channels, 28×28 patches).
2. An adaptor (two-layer MLP) projects them to 512 dimensions.
3. Gaussian noise (σ = 0.015) added to the projected features creates synthetic
   anomalies. A discriminator learns to separate both.
4. Image score: 0.7 × maximum + 0.3 × mean of the patch probabilities.

| Parameter | Value |
|---|---|
| Image size | 224 (benchmark preprocessing) |
| Batch size | 32 images for the features, 256 patches for training |
| Epochs | up to 200, stops after 30 epochs without improvement |
| Learning rate | 2e-4 adaptor, 1e-4 discriminator (Adam, cosine schedule) |

## Differences from the published method

- Binary cross-entropy instead of the truncated L1 loss
- Two-layer adaptor with BatchNorm instead of one linear layer
- Separate optimizer steps for discriminator and adaptor
- Image score with a mean component instead of the maximum

## Known issue

On Casting the reference AUROC is 0.41–0.67. A value below 0.5 means that defective
parts get lower scores than good ones. The cause has not been determined.

## Files

| File | Purpose |
|---|---|
| `src/run_benchmark.py` | training, scoring, metrics |
| `src/train.py` | networks and training loop |
| `src/detector.py` | loads the saved detector for profiling |

Origin and licences: [THIRD_PARTY_NOTICES.md](../../THIRD_PARTY_NOTICES.md)
