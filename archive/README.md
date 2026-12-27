# Archive

Historical material from the first version of the benchmark. Nothing here is
used by the code, and the files are kept exactly as they were.

| Path | Content |
|---|---|
| `logs/` | Console logs of the original runs (April 2026) |
| `reports/` | Working reports and audits written during development |
| `reports/reporty/` | Copies of 60 `results.json` files; identical to the ones in `experiments/` |
| `models/patchcore/train.py` | Early stand-alone PatchCore script |
| `simplenet_custom/` | Earlier variant of SimpleNet with its README; origin of the SimpleNet results in `experiments/` |

Notes for readers:

- `simplenet_custom/` differs from the published method in many points and was replaced
  ([docs/simplenet_implementation.md](../docs/simplenet_implementation.md)). `train.py` and
  `run_benchmark.py` have the same code as in the first version, except for one call that
  stores the detector (`tools/ast_check.py`). To run it again, check out the branch
  `benchmark-v2` at commit `88aad10`.
- `models/patchcore/train.py` was never called by the benchmark. It uses a
  WideResNet-50-2 and 9 neighbours, while the benchmark runs a ResNet-50 and 15
  neighbours, and it reads `train/good/`, a directory the split manager does not
  create. It is the origin of the wrong backbone in the old README.
- `logs/benchmark_pcb1_run.log` documents a foreign process holding 5.66 GiB of
  GPU memory during the PCB1 runs. The PatchCore run failed because of it and was
  repeated (`logs/benchmark_pcb1_patchcore_retry.log`). Latency values from that
  period should be read with care.
- The reports describe the state of the code at the time of writing. The current
  protocol is in [`docs/benchmark_protocol.md`](../docs/benchmark_protocol.md).
