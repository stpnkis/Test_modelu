# SimpleNet: implementation and agreement with the original

SimpleNet of this benchmark is a readable version of the official code in the
configuration of its `run.sh`. The goal is agreement with the published method, not the
highest AUROC. A weak result on a dataset is a valid result.

- Paper: Liu et al., *SimpleNet: A Simple Network for Image Anomaly Detection and
  Localization*, CVPR 2023, <https://arxiv.org/abs/2303.15140>
- Official code: <https://github.com/DonaldRR/SimpleNet>, commit
  `351a2b8d4e8cfc944dbccbf9bc6ceda930c6f26b`, MIT licence. Unmodified copies of the used
  files are in [`third_party/simplenet_official/`](../third_party/simplenet_official/);
  only tests and the reference check use them.
- The previous variant is in [`archive/simplenet_custom/`](../archive/simplenet_custom/).
  Its results in `experiments/` do not represent SimpleNet.

Where paper and code differ, the code decides, because agreement with it can be verified
numerically. The only exception is the input size: the common preprocessing of the
benchmark (shorter side 256, centre crop 224) is that of the paper; `run.sh` uses 329/288.

## Parts

| Part | Implementation (`models/simplenet/src/`) | Official function |
|---|---|---|
| Backbone | WideResNet-50-2, `IMAGENET1K_V1`, frozen, evaluation mode, ends after `layer3` | `backbones.load`, `NetworkFeatureAggregator` |
| BatchNorm statistics | one image of ones in training mode before the first use, see below | `NetworkFeatureAggregator.feature_dimensions` |
| Neighbourhood | 3×3 around every position of `layer2` and `layer3` (`unfold`, padding 1) | `PatchMaker.patchify` |
| Common grid | `layer3` bilinear to the grid of `layer2`: 28×28 patches for 224 px | `SimpleNet._embed` |
| Dimension | each layer averaged to 1536, concatenated, averaged to 1536 | `MeanMapper`, `Preprocessing`, `Aggregator` |
| Adaptor | `Linear(1536, 1536)` with bias | `Projection` |
| Discriminator | `Linear(1536, 1024)`, BatchNorm, LeakyReLU 0.2, `Linear(1024, 1, bias=False)` | `Discriminator` |
| Initialisation | Xavier normal for the weights of linear layers | `init_weight` |
| Noise | σ = 0.015 on the output of the adaptor, drawn on the CPU | `SimpleNet._train_discriminator` |
| Loss | `mean(max(0, 0.5 − D(normal))) + mean(max(0, 0.5 + D(noisy)))` | same |
| Step | normal and noisy features in one batch, one common step, no gradient clipping | same |
| Optimizers | adaptor: AdamW, 1e-4, weight decay 0.01; discriminator: Adam, 2e-4, weight decay 1e-5; no schedule | `SimpleNet.load` |
| Batches | 8 images, shuffled, the last batch can be smaller | `main.py`, `run.sh` |
| Duration | 160 epochs | 40 meta epochs × 4 |
| Image score | maximum of `−D` over the patches, no sigmoid | `SimpleNet._predict`, `PatchMaker.score` |

The features are computed again in every epoch, as in the original. The fit time therefore
includes 160 passes over the training images through the backbone.

Scores are unbounded and can be negative. A higher score means more anomalous.

## Intended deviation: selection of the model

The official code evaluates the **test set** after every fourth epoch and keeps the model
with the best image AUROC. The protocol of the benchmark forbids any use of test data
before the final evaluation. The model **after the last epoch** is used instead, without
early stopping and without a selection by the loss. Published values, which are maxima over
40 tests, can therefore be higher.

## A side effect that is reproduced

`SimpleNet.load` determines the feature dimensions by passing an image of ones through the
backbone. At this moment the backbone is still in training mode, so all BatchNorm layers
update their running statistics once (momentum 0.1). All later features depend on these
changed statistics.

This is probably unintended and is not mentioned in the paper, but the published code works
this way. `pass_dummy_image` in `model.py` repeats the step. With the ImageNet weights it
changes the feature vectors of eight ordinary photographs by 15 % on average (relative
Euclidean distance, 224 px).

## Differences between paper and official code

| Point | Paper | Official code, used here |
|---|---|---|
| Adaptor | without bias | with bias |
| Optimizer of the adaptor | Adam, weight decay 1e-5 | AdamW, weight decay 0.01 (default) |
| Batch size | 4 | 8 |
| Input size | 256/224 | 329/288 in `run.sh`; the benchmark uses 256/224 |
| Order of the steps in the feature extractor | average, then resize | resize, then average (equal up to rounding) |
| Image score | equation 11: maximum over the patch grid; the text speaks of the maximum of the interpolated and smoothed map | maximum over the patch grid |
| Selection of the model | not described | best test AUROC |

## Remaining differences from the official code

| Difference | Influence on the scores |
|---|---|
| Last epoch instead of the best test result | intended, see above |
| Input 256/224 instead of 329/288 | intended, common preprocessing |
| `layer4` is not computed | none, it is not used; the features are identical |
| No anomaly map and no pixel metrics | none |
| Test images are scored one by one instead of in batches of 8 | rounding at most |
| No evaluation between the epochs, so another random stream for the noise after epoch 4 | same distribution; the reference check evaluates like the original and uses the same stream |

## Verification

`tests/test_simplenet_official.py` runs the original files and compares the results. Measured
on the CPU with PyTorch 2.1.0 and a backbone with random weights:

| Comparison | Limit | Measured |
|---|---:|---:|
| Features, 224 and 288 px, largest absolute difference | 1e-5 | 0 |
| Adaptor and discriminator, `train` and `eval`, absolute | 1e-6 | 0 |
| 12 training steps: loss, `p_true`, `p_fake`, relative | 1e-4 | 0 |
| 12 training steps: all weights and BatchNorm statistics, relative | 1e-4 | 0 |
| Training from the same seed, including initialisation, image order, preprocessing and noise, relative | 1e-4 | 0 |
| Image scores against `_predict`, absolute | 1e-5 | 0 |

`tests/test_simplenet_benchmark.py` runs `run_benchmark.py` on artificial images: equal
scores with the same seed, equal scores of the saved detector in a new process, ten training
images with an incomplete last batch. `tests/test_simplenet_check.py` shows that the
reference check gives the same AUROC series as the original `train()`.

`python tools/simplenet_mutation_check.py` introduces three errors in a copy of the code
(reversed sign, no 3×3 neighbourhood, binary cross-entropy). The tests notice each of them.

**Not verified yet:** agreement on a GPU and on real data. `tools/simplenet_check.py` compares
with the unmodified original on Wood, Screw and Pill of MVTec AD. The benchmark refuses every
run of SimpleNet until this comparison has passed. Its rules were fixed before the first run:

1. The tests above pass on the GPU.
2. The AUROC after the last epoch differs by at most 0.01 in every category.
3. If a category exceeds this, the original code is run once more with the same seed. The
   category passes with a note if the two runs of the original differ from each other by at
   least as much as the new implementation from the first one. Otherwise it fails.

`reference_check/summary.json` contains all values. The third rule is not a larger tolerance:
it asks whether the original repeats its own result.
