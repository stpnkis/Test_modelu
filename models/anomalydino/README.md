# AnomalyDINO

Reimplementation of AnomalyDINO (Damm et al., WACV 2025,
[official code](https://github.com/dammsi/AnomalyDINO)).

```bash
python benchmark/run.py --dataset bottle --model anomalydino
```

## Method

1. A frozen DINOv2 ViT-S/14 extracts patch features. The outputs of the last four
   blocks (8–11) are concatenated to 1536 dimensions.
2. The normalised features of all training patches form the memory bank (256 patches
   per image at 224×224).
3. Every test patch gets the cosine distance to its nearest neighbour in the memory
   bank. The image score is the mean of the highest 1 % of the distances, at least one
   patch.

No network is trained. The seed influences only the split.

| Parameter | Value |
|---|---|
| Backbone | `dinov2_vits14` (torch.hub) |
| Blocks | 8, 9, 10, 11 |
| Aggregation | mean of the top 1 % of patches |
| Batch size | 1 |

## Differences from the official code

- 224×224 centre crop instead of a resolution of 448
- Features of four blocks instead of the last one
- No background masking and no rotated copies of the training images

With 256 patches, the top 1 % are two patches.

## Notes

- The memory bank is not subsampled. GPU memory and latency therefore grow with the
  number of training images.
- The DINOv2 code comes from torch.hub without a fixed revision. The original benchmark stored
  it in the Docker volume `anomalydino_dino_hub_cache`. `tools/model_weights.py` copies this
  version into `container_cache/`, or downloads the current one if the volume is missing. Its
  digest is stored with every result. The weights are checked by their SHA-256.

## Files

| File | Purpose |
|---|---|
| `src/run_benchmark.py` | memory bank, scoring, metrics |
| `src/train.py` | feature extractor; the rest is a stand-alone tool |
| `src/detector.py` | loads the saved detector for profiling |

Origin and licences: [THIRD_PARTY_NOTICES.md](../../THIRD_PARTY_NOTICES.md)
