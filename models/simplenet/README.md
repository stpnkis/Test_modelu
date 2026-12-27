# SimpleNet

Equivalent to the official code of SimpleNet (Liu et al., CVPR 2023,
[code](https://github.com/DonaldRR/SimpleNet), commit `351a2b8`) in the configuration of
its `run.sh`, with one intended deviation: the model after the last epoch is used, because
the original selects the best epoch with test data.

```bash
python benchmark/run.py --dataset bottle --model simplenet
```

## Method

1. A frozen WideResNet-50-2 (torchvision, `IMAGENET1K_V1`) provides features of `layer2` and
   `layer3`. The 3×3 neighbourhood of every position is averaged to one vector with 1536
   values, 28×28 vectors per image.
2. An adaptor (one linear layer) transforms them.
3. Gaussian noise (σ = 0.015) on the adapted features creates artificial anomalies. A small
   discriminator learns to give normal features a high and noisy ones a low output.
4. Image score: largest negative output of the discriminator over all patches. It is
   unbounded and can be negative.

| Parameter | Value |
|---|---|
| Image size | 224 (benchmark preprocessing) |
| Batch size | 8 images |
| Epochs | 160, no early stopping |
| Adaptor | AdamW, learning rate 1e-4, weight decay 0.01 |
| Discriminator | Adam, learning rate 2e-4, weight decay 1e-5 |

The configuration is fixed (`SimpleNetConfig` in `src/model.py`) and has no command-line
options. All values are stored in `results.json`.

Details, differences between paper and code, and the numerical comparison with the original:
[docs/simplenet_implementation.md](../../docs/simplenet_implementation.md).

## Reference results

The results in `experiments/` come from an earlier variant that differed from the published
method in many points ([archive/simplenet_custom](../../archive/simplenet_custom/)). They
say nothing about SimpleNet. `tools/compare_results.py` shows them without judging the
differences.

## Files

| File | Purpose |
|---|---|
| `src/run_benchmark.py` | training, scoring, metrics |
| `src/model.py` | configuration, feature extractor, adaptor, discriminator, score |
| `src/train.py` | training loop |
| `src/detector.py` | loads the saved detector for profiling |

Every run also writes `training_log.csv` with the loss, `p_true` and `p_fake` of each epoch:
the shares of normal and noisy patches on the right side of the margin.

Origin and licences: [THIRD_PARTY_NOTICES.md](../../THIRD_PARTY_NOTICES.md)
