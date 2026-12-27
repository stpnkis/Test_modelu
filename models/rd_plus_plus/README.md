# RD++

RD++ (Tran Dinh Tien et al., CVPR 2023), derived from the
[official code](https://github.com/tientrandinh/Revisiting-Reverse-Distillation).

```bash
python benchmark/run.py --dataset bottle --model rd_plus_plus
```

## Method

1. A frozen WideResNet-50-2 (torchvision, `IMAGENET1K_V1`) provides features of
   `layer1`, `layer2` and `layer3`.
2. Projection layers and a bottleneck compress them, a decoder reconstructs them.
3. Training uses defect-free images and the same images with a noise patch. The loss
   combines the reconstruction of the encoder features with optimal transport,
   reconstruction and contrast terms of the projections.
4. The anomaly map is the sum of the cosine distances between encoder and decoder of
   all three layers, smoothed with a Gaussian filter (σ = 4). The image score is its
   maximum.

| Parameter | Value |
|---|---|
| Image size | 224 (benchmark preprocessing) |
| Batch size | 16, optimizer step every 2 batches |
| Epochs | up to 200, stops after 30 epochs without improvement |
| Learning rate | 1e-3 projections, 5e-3 decoder and bottleneck (Adam) |
| Weight of the projection loss | 0.2 |

## Differences from the official code

- Gaussian-filtered noise instead of simplex noise
- Best epoch chosen by the training loss
- Shared benchmark preprocessing (centre crop 224)

## Notes

- RD++ is the only method whose anomaly maps are evaluated (AU-PRO, only for datasets
  with masks).
- The smoothing runs on the CPU and is part of the latency in `profile.json`.
- `train.py` falls back to a simpler loss if `geomloss` is missing. The image contains
  `geomloss`; the log would show a warning otherwise.

## Files

| File | Purpose |
|---|---|
| `src/run_benchmark.py` | training, scoring, metrics |
| `src/train.py` | networks, losses, training loop |
| `src/detector.py` | loads the saved detector for profiling |

Origin and licences: [THIRD_PARTY_NOTICES.md](../../THIRD_PARTY_NOTICES.md)
