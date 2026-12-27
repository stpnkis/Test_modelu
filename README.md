# Anomaly Detection Benchmark

Comparison of four unsupervised anomaly detection methods on industrial inspection
images. All methods train on defect-free images only and share the same splits,
preprocessing, threshold rule and metrics.

The benchmark answers two questions:

1. How reliably does each method separate good parts from defective ones, and at
   what inference latency and GPU memory?
2. How many defect-free training images does it need (few-shot study)?

| Method | Backbone | Principle | Implementation |
|---|---|---|---|
| [PatchCore](models/patchcore/README.md) | ResNet-50 | memory bank with coreset, nearest neighbours | anomalib 1.2.0 |
| [RD++](models/rd_plus_plus/README.md) | WideResNet-50-2 | reverse distillation with projection layers | derived from the official code |
| [SimpleNet](models/simplenet/README.md) | WideResNet-50-2 | discriminator trained on noisy features | equivalent to the official code, last epoch |
| [AnomalyDINO](models/anomalydino/README.md) | DINOv2 ViT-S/14 | memory bank of DINOv2 patches | reimplementation |

The method is specified in [docs/benchmark_protocol.md](docs/benchmark_protocol.md),
the changes against the first version in [CHANGES.md](CHANGES.md).

## Structure

```
benchmark/     command line, orchestration, GPU check, configuration (host)
shared/        splits, preprocessing, threshold, metrics, results, profiling
models/        one directory per method: Dockerfile, source code, README
tools/         comparison of results, dataset inspection, reports, code check
tests/         test suite; tests/reference/ holds frozen original modules
docs/          protocol, runbook, implementation of SimpleNet
third_party/   unmodified official SimpleNet code, used for comparison only
experiments/   reference results of April 2026, read-only
archive/       old logs, reports and scripts, not used by the code
```

Created locally and not versioned: `datasets/`, `splits_v2/`, `container_cache/` (pretrained
weights), `brno_state/` (logs and state of the queue). New results go to `experiments_v2/`.

## Requirements

- Linux with an NVIDIA GPU, driver and `nvidia-smi`. The benchmark refuses to run
  without them, because it checks that the GPU is free.
- Docker with Compose v2 and the NVIDIA Container Toolkit
- Python 3.10 or newer on the host
- Internet access once, to fill the cache of pretrained weights; runs have no network
- 60 GB of free disk space for the complete plan of `tools/brno.py`, which uses about 45 GB
  (saved detectors, checkpoints)

The reference results come from an RTX 3090 (24 GB).

## Installation

```bash
git clone <repository> Test_modelu_v2
cd Test_modelu_v2
python3 -m venv .venv && source .venv/bin/activate
bash setup.sh        # creates datasets/ and installs the host dependencies

# Build the images; skip this if they already exist (see below)
for m in patchcore rd_plus_plus simplenet anomalydino; do
    docker compose -f models/$m/docker-compose.yml build
done
```

Keep existing images. Direct dependencies are pinned, indirect ones are not, so a
rebuilt image can contain other library versions.

The host itself needs only NumPy, PyYAML and Pillow; the other packages in
`requirements.txt` are for the test suite.

## Data

The datasets are not part of the repository. The image counts are checked before
every run and must match `shared/dataset_registry.py`.

| ID | Source | OK images | NOK images | Masks |
|---|---|---:|---:|---|
| `bottle` | MVTec AD, Bottle | 229 (209 train, 20 test) | 63 | yes |
| `wood` | MVTec AD, Wood | 266 (247 train, 19 test) | 60 | yes |
| `pcb1` | VisA, PCB1 | 1004 | 100 | yes |
| `casting` | Kaggle, Casting Product 512×512 | 519 | 781 | no |
| `can` | MVTec AD 2, Can (public test set) | 412 train, 46 validation, 72 test | 90 | yes |
| `vial` | MVTec AD 2, Vial (public test set) | 291 train, 41 validation, 35 test | 105 | yes |

`bottle`, `wood`, `pcb1` and `casting` use a flat layout:

```
datasets/<id>/ok/       defect-free images
datasets/<id>/nok/      defective images
datasets/<id>/masks/    optional, same file stem as the image in nok/
```

The OK images of `bottle` and `wood` must be named `train_*` and `test_*` according
to the published split. The prefix decides which images form the test set.

`can` and `vial` keep the published layout one level deeper:

```
datasets/can/can/train/good/
datasets/can/can/validation/good/
datasets/can/can/test_public/good/
datasets/can/can/test_public/bad/
datasets/can/can/test_public/ground_truth/bad/    <image>_mask.png
```

A dataset directory must not be a symbolic link, because the link target is not
visible in the containers. To use data stored elsewhere, create hard links (same
file system) or a bind mount:

```bash
cp -alL /path/to/datasets/. datasets/
# or
sudo mount --bind /path/to/datasets datasets
```

Check a dataset without starting a model:

```bash
python benchmark/run.py --dataset bottle --validate-only
python tools/inspect_dataset.py --dataset bottle    # dimensions, masks, alignment
```

## Usage

### Complete benchmark without supervision

```bash
python tools/brno.py preflight --original /path/to/original/checkout --mvtec /path/to/mvtec_ad
python tools/brno.py smoke      # up to 15 minutes, compares with the reference
python tools/brno.py run        # all planned runs; the same command continues later
python tools/brno.py status     # progress, problems, remaining time
```

`run` starts only after the two checks have passed for the current code. A failed run does not
stop the others, and an occupied GPU only delays them. The plan, the rules and the procedure
for the benchmark computer are in [docs/BRNO_RUNBOOK.md](docs/BRNO_RUNBOOK.md).

### Single runs

Two things are needed once before the first run:

```bash
python tools/model_weights.py                                      # fills container_cache/
python tools/check_reference_data.py --original /path/to/original/checkout
```

```bash
# All methods with all training images and seeds 42, 1337, 2026
python benchmark/run.py --dataset bottle --all-models

# One method and one seed
python benchmark/run.py --dataset bottle --model patchcore --seeds 42

# Few-shot study: all training sizes of the dataset, seed 42 only
python benchmark/run.py --dataset bottle --all-models --mode fewshot

# Other training size or preprocessing
python benchmark/run.py --dataset bottle --model patchcore --n-train-ok 50
python benchmark/run.py --dataset bottle --model patchcore --preprocessing-mode high_accuracy

# Rebuild summary.json from existing results
python benchmark/run.py --dataset bottle --all-models --aggregate-only
```

Defaults are in [benchmark/config.yaml](benchmark/config.yaml), all options in
`python benchmark/run.py --help`. The exit code is 0 on success, 1 if a run failed,
2 if nothing could be started or the benchmark was stopped, 3 if the dataset is refused
because of its data or SimpleNet because of its comparison, and 130 after Ctrl+C.

What to expect:

- **Finished runs are skipped** if their fingerprint (configuration, dataset, split,
  code) matches. Otherwise the command ends with an error before it starts anything.
  Existing results are never overwritten.
- **Every dataset needs a passed check.** Its runs start only after
  `tools/check_reference_data.py` has confirmed that images and splits are those of the
  original benchmark (`reference_data_required` in the configuration). A problem blocks
  only its own dataset. Training sizes that the original benchmark did not use are
  refused as well.
- **SimpleNet needs a passed comparison** with the official code
  (`tools/simplenet_check.py`). With `--all-models`, only SimpleNet is left out.
- **The GPU must be free.** A compute process of anybody else prevents a start and
  stops a running container. Graphics processes are allowed up to a total of 100 MiB;
  change this with `--gpu-display-limit-mb`.
- **Failed runs** are moved to `experiments_v2/_aborted/` with the reason in
  `aborted.json`. `benchmark/run.py` then skips the remaining seeds of this method and goes on
  with the next one; `tools/brno.py run` goes on with the next seed.
- **Output directories** must start with `experiments_` and `splits_`. The reference
  directory `experiments/` is refused.

## Outputs

```
experiments_v2/<dataset>/<model>/mode=<mode>/n_train=<N>/
├── summary.json          mean and standard deviation over the seeds
└── seed=<seed>/
    ├── results.json      metrics, configuration, environment, fingerprint
    ├── predictions.csv   score, label and prediction of every test image
    ├── profile.json      latency and memory of the saved detector
    ├── detector.json     detector configuration and reference scores
    ├── training_log.csv  SimpleNet only: loss, p_true and p_fake of every epoch
    └── detector.pt       tensors needed for inference (not versioned)
```

Use `profile.json` for latency and memory. The `runtime` block of `results.json`
exists only for comparison with the reference results; its values are not comparable
between methods. The fields are described in the
[protocol](docs/benchmark_protocol.md#6-latency-and-memory).

## Reproduction

```bash
# Compare new results with the reference results
python tools/compare_results.py --dataset bottle --seed 42

# Check that all datasets and splits are those of the original benchmark
python tools/check_reference_data.py --original /path/to/original/checkout

# Show that the computation code still equals the original version
python tools/ast_check.py

# Compare SimpleNet with the unmodified official code (see the runbook)
python tools/simplenet_check.py compare

# Few-shot tables of the reference results
python tools/fewshot_report.py --experiments-root experiments
```

The comparison lists AUROC, AU-PR, FN, FP and the threshold of every run and ends
with exit code 1 if a value is outside the tolerance in `benchmark/config.yaml`.
SimpleNet is shown but not judged, because its reference results come from another
implementation.

Exact equality on a GPU is not guaranteed. PatchCore and AnomalyDINO do not train a
network and should differ only in the last digits. RD++ and SimpleNet are trained;
some CUDA operations are not deterministic, so the results can differ slightly.

The complete procedure for the benchmark computer, including backups, is in
[docs/BRNO_RUNBOOK.md](docs/BRNO_RUNBOOK.md).

## Tests

```bash
python -m pytest
```

The tests need neither a GPU nor Docker nor the datasets. The PatchCore part of
`tests/test_adapters.py` is skipped if anomalib is not installed. These adapter
tests build the full networks with random weights and take a few minutes; leave them
out with `--ignore=tests/test_adapters.py`. `tests/test_brno.py` runs the queue with
simulated containers, which also takes a few minutes; the output of a complete simulation
can be seen with `python tests/brno_simulation.py --create /tmp/simulation`.

## Known limitations

- **PCB1 is not the official VisA split.** The test images are the last 100 OK images
  by file name. By file number, only 12 of them belong to the official test set, so
  the results are not comparable with published ones.
- **The reference results of SimpleNet do not represent the method.** They come from an
  earlier variant that differed from the publication. The current implementation equals the
  official code numerically, but uses the last epoch, while the original selects the best
  one with test data ([details](docs/simplenet_implementation.md)). It has not been run on a
  GPU yet.
- **All methods use the same preprocessing** (224×224 centre crop), which differs from
  the settings in the original papers. The crop removes the image border, so defects
  there are not visible to any method.
- **Seeds do not always change the data.** With all training images, the three seeds of
  Can and Vial use identical images. For deterministic methods, the standard deviation
  there says nothing about the variability of the data.
- **AU-PRO** is available for RD++ only and uses only defective images. The value is
  understated: the curve consists of 300 evenly spaced thresholds, and the point at the
  limit of the false positive rate, 0.3, is missing in the integral. The metric was kept, so
  that results stay comparable with the reference. The value on PCB1 is unusually low
  (0.22–0.25) and has not been explained yet.
- **The fit time of PatchCore contains a validation pass over the test set,** which anomalib
  performs after building the memory bank. It does not influence the scores, but the value is
  longer than the pure preparation time.
- **Not everything is pinned:** indirect Python dependencies and the revision of the DINOv2
  code. The digests of all pretrained weights are checked before every run, and the digest of
  the DINOv2 code is stored with the results.
- **The GPU is checked at intervals** (5 s, 2 s during profiling). A foreign process that
  starts and ends between two samples is not noticed.
- **The reference results** have no commit ID (`git_sha` is "unknown"), and at least one
  foreign process used the GPU during the PCB1 runs. Their latency and memory values
  should not be used.

## Licence

No licence has been chosen for this repository yet. The origin and licences of adopted
code, libraries, weights and datasets are listed in
[THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
