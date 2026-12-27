# PatchCore

PatchCore (Roth et al., CVPR 2022) from
[anomalib](https://github.com/open-edge-platform/anomalib) 1.2.0.

```bash
python benchmark/run.py --dataset bottle --model patchcore
```

## Method

1. A frozen ResNet-50 (timm, ImageNet weights) extracts patch features of `layer2`
   and `layer3`.
2. Greedy coreset subsampling keeps 10 % of the training patches as a memory bank.
3. The image score is the distance of the most unusual patch to the memory bank,
   weighted with its 15 nearest neighbours.

No network is trained. The seed influences the split and the coreset.

| Parameter | Value |
|---|---|
| Backbone | `resnet50` (timm 1.0.25, `a1_in1k` weights) |
| Layers | `layer2`, `layer3` |
| Coreset ratio | 0.1 |
| Neighbours | 15 |
| Batch size for fitting and scoring | 32 |

The published method uses a WideResNet-50-2 and other settings; the results are not
those of the paper.

## Notes

- anomalib only builds the memory bank. Validation and test images are scored directly
  with the resulting torch model, so anomalib cannot divide the images again.
- **The fit time includes a validation pass over the test set.** `Engine.fit` of
  anomalib runs it after the memory bank is finished. It does not influence the scores,
  but the measured time is longer than the pure preparation of the detector.
- The saved detector contains the backbone and the memory bank, not the embeddings of
  all training patches that the model object still holds after fitting.

## Files

| File | Purpose |
|---|---|
| `src/run_benchmark.py` | fitting, scoring, metrics |
| `src/detector.py` | loads the saved detector for profiling |

An early stand-alone script with a WideResNet-50-2 is in
[`archive/models/patchcore/`](../../archive/models/patchcore/). The benchmark never
used it.

Origin and licences: [THIRD_PARTY_NOTICES.md](../../THIRD_PARTY_NOTICES.md)
