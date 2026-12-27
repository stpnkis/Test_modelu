# Benchmark protocol

How the benchmark divides the data, evaluates the methods and measures latency and
memory. The protocol is the same for all methods.

1. [Splits](#1-splits)
2. [Preprocessing](#2-preprocessing)
3. [Threshold](#3-threshold)
4. [Metrics](#4-metrics)
5. [Runs and seeds](#5-runs-and-seeds)
6. [Latency and memory](#6-latency-and-memory)
7. [Traceability](#7-traceability)
8. [Protection of existing data](#8-protection-of-existing-data)
9. [Comparison with the reference results](#9-comparison-with-the-reference-results)

## 1. Splits

`shared/split_manager.py` is the only source of splits. Policy and image counts of
every dataset are defined in `shared/dataset_registry.py`.

| Policy | Datasets | test/ok | val/ok | train/ok |
|---|---|---|---|---|
| `official_test` | Bottle, Wood | published test images | drawn from the published training images | drawn from the rest |
| `positional_holdout` | PCB1 | last 100 images in sorted order | drawn from the other images | drawn from the rest |
| `custom_holdout` | Casting | drawn from all images | drawn from the rest | drawn from the rest |
| `fixed_official` | Can, Vial | published public test images | published validation images | published training images |

"Drawn" means: the sorted list is shuffled with `random.Random(seed)`, and the images
are taken from the front. All defective images are always used for testing.

| Dataset | Policy | train/ok | val/ok | test/ok | test/nok |
|---|---|---:|---:|---:|---:|
| Bottle | `official_test` | 159 | 50 | 20 | 63 |
| Wood | `official_test` | 197 | 50 | 19 | 60 |
| PCB1 | `positional_holdout` | 804 | 100 | 100 | 100 |
| Casting | `custom_holdout` | 365 | 50 | 104 | 781 |
| Can | `fixed_official` | 412 | 46 | 72 | 90 |
| Vial | `fixed_official` | 291 | 41 | 35 | 105 |

**PCB1 is not the official VisA split.** The published split has the same sizes, but
only 12 of its 100 defect-free test images are in this test set (compared by file
number). Earlier versions of the code and documentation called this split official.

**The images of PCB1 are those of the original benchmark** and are not aligned or converted
again. `tools/check_reference_data.py` compares number, names, dimensions and content of all
images and masks, and all splits including the image order, with the original checkout.
Without a passed check for exactly the current data, no run of PCB1 starts.

**Effect of the seed.** On Casting the seed changes training, validation and test
images, on Bottle, Wood and PCB1 training and validation images. On Can and Vial it
changes only few-shot training subsets; with all training images the three seeds use
identical data.

**Few-shot subsets.** For one dataset and seed, validation and test images do not depend
on the training size, and smaller training sets are contained in larger ones.

Every split is stored as `splits_v2/<dataset>/seed<seed>/n<N>/` with links to the
images and a `manifest.json`. The manifest lists the files of all parts and, for every
image, its SHA-256, width and height.

## 2. Preprocessing

`shared/preprocessing.py`, identical for training, validation and test images:

| Mode | Steps | Size |
|---|---|---|
| `baseline` (default) | shorter edge to 256 px (bilinear), centre crop 224 | 224×224 |
| `high_accuracy` | resize to a square | 448×448 |
| `edge_safe` | resize keeping the aspect ratio, pad to a square | 224×224 |

All modes end with the ImageNet normalisation. There is no augmentation and no
geometric alignment of the images. RD++ adds noise patches to copies of the training
images, which is part of the method.

The centre crop removes about 12.5 % of the shorter edge in total, and more of the
longer one. Defects in this area are not visible to any method.

## 3. Threshold

The threshold is the 0.98 quantile of the scores of val/ok
(`np.quantile(scores, 0.98)`, `shared/thresholding.py`). Defective or test images are
never used for it. An image is predicted as defective if its score reaches or exceeds
the threshold.

`max` and `k_sigma` (mean + k × standard deviation) are available as alternatives in
the configuration; no reference result uses them.

## 4. Metrics

`shared/metrics.py`:

| Metric | Meaning |
|---|---|
| AUROC | ranking of the test images, independent of the threshold |
| AU-PR (`average_precision`) | area under the precision-recall curve, defective = positive |
| Precision, recall, F1 | at the threshold from section 3 |
| AU-PRO | overlap with the defect regions, integrated up to a false positive rate of 0.3 |

AU-PRO is computed for RD++ on datasets with masks, from the defective images only.
Otherwise it is `"N/A"` with a reason.

FN and FP are not stored separately; they follow from `predictions.csv`.

## 5. Runs and seeds

| Mode | Training images | Seeds |
|---|---|---|
| `main` | all available (table in section 1) | 42, 1337, 2026 |
| `fewshot` | all levels of the dataset, e.g. 10, 25, 50, 100, 159 for Bottle | first seed only (42) |

Main results are given as mean and sample standard deviation over the seeds.

The largest few-shot level uses the same directory as the main run. Its `summary.json`
is therefore rewritten with a single seed; `--aggregate-only` rebuilds it for all seeds.

`set_seed` seeds Python, NumPy and PyTorch and selects deterministic cuDNN algorithms.
Some CUDA operations remain non-deterministic, so trained methods can differ between
runs with the same seed.

`fit_time_s` in `results.json` is the time for the preparation of the detector. **For
PatchCore it includes a validation pass over the test set** that anomalib performs
after building the memory bank. It does not influence the scores, but the time is not
the pure preparation time. The backbone weights come from a local cache, so no time contains
a download; the reference results do contain it. For SimpleNet it includes loading the training images and passing
them through the backbone in each of the 160 epochs, as in the official code.

## 6. Latency and memory

After scoring, a run saves the finished detector: only what is needed for inference,
without gradients, optimizers or training features. A **new process** then loads it and
measures (`shared/profile_detector.py`). Nothing left over from training can influence
the values.

**Measured operation**, the same for all methods: from the preprocessed image tensor on
the GPU to the finished image score as a Python number.

| Included | Not included |
|---|---|
| all networks and the memory bank search | reading and decoding the image |
| RD++: anomaly map, transfer to the CPU, smoothing, maximum | resizing, cropping, normalisation |
| SimpleNet and AnomalyDINO: aggregation of the patches | transfer of the input to the GPU |
| transfer of the score to the CPU | comparison with the threshold |

**Procedure**

1. Load the detector and check its SHA-256.
2. Store the idle memory.
3. 10 warm-up iterations, then 500 measured ones: batch size 1, always the first image
   of test/ok, `torch.cuda.synchronize()` before and after each iteration.
4. Store the peak memory since step 2.
5. Score at least eight images from both ends of the test set (defect-free and
   defective), in the batch size of the original run. The profile is saved only if all
   scores agree with the original ones to a relative difference of 1e-4. If a method has
   negative scores (SimpleNet), the difference is taken relative to the largest score,
   because a score can be close to zero.

**`profile.json`**

| Field | Content |
|---|---|
| `latency` | `mean_ms`, `std_ms`, `median_ms`, `p95_ms`, `min_ms`, `max_ms` |
| `memory.idle` | GPU memory after loading, `allocated_mb` and `reserved_mb` |
| `memory.peak` | highest GPU memory during inference, `allocated_mb` and `reserved_mb` |
| `score_check` | number of images and largest difference from the original scores |
| `gpu_exclusivity` | whether the GPU was free (section 7) |

Memory is given in MiB. *Allocated* is the memory of tensors, *reserved* includes the
cache of PyTorch. Neither contains the CUDA context of the process (typically several
hundred MiB); `gpu_exclusivity.own_max_memory_mb` is the value of nvidia-smi, which
does.

**Values in `results.json`.** The `runtime` block keeps the original measurement at the
end of the training process (30 iterations). Do not compare it between methods:

- the measured steps differ, e.g. RD++ without smoothing,
- the memory contains objects left over from fitting, e.g. the embeddings of all
  training patches of PatchCore and a second copy of the memory bank of AnomalyDINO.

## 7. Traceability

**Fingerprint.** `results.json` and `profile.json` contain a `fingerprint` block:

| Field | Digest of |
|---|---|
| `config_sha256` | method, dataset, seed, training size, preprocessing, threshold rule |
| `dataset_sha256` | names and content of all images and masks |
| `split_sha256` | assignment of the images to train, val and test |
| `code_sha256` | `benchmark/`, `shared/`, `models/<method>/` and `requirements.txt`, i.e. including `config.yaml`, Dockerfile, compose file and requirements; without Markdown files |
| `run_sha256` | the four digests above |

**Environment.** The `environment` block contains the commit (`git_sha`), whether the
code had uncommitted changes (`git_dirty`), the Docker image ID, library versions and
the GPU. The commit is recorded but not part of the fingerprint, so a commit that
changes only documentation does not invalidate finished runs.

**Pretrained weights.** `pretrained_weights` in `results.json` contains name and SHA-256 of the
file that the run used, for AnomalyDINO also a digest of the DINOv2 code. The expected digests
are listed in `benchmark/weights.py`; a run does not start with other files.

**GPU.** `nvidia-smi` is queried on the host before every step and during it (every 5 s,
every 2 s during profiling).

| Process | Before a run | During a run |
|---|---|---|
| Compute process outside the own container (`C`, `C+G`) | no start | run is stopped and set aside |
| Graphics processes (`G`), in total up to the limit (100 MiB) | allowed | allowed, recorded |
| Graphics processes above the limit | no start | recorded, `exclusive` is `false` |

`gpu_exclusivity.exclusive` is `true` if every sample was free, `false` if not, and
`null` if a sample failed. Of foreign processes only the program name, type and memory
are stored. Processes that start and end between two samples are not noticed.

## 8. Protection of existing data

- Output directories must be `experiments_*` and `splits_*` inside the repository. The
  reference data in `experiments/` cannot be selected as output.
- An existing split is reused if it is identical. If not, the command fails;
  `--overwrite-splits` replaces it.
- A finished run with the same fingerprint is skipped. With another fingerprint, or if
  files are missing, the command fails before anything is started.
- If only `profile.json` is missing, only the profiling is repeated.
- Datasets, splits and pretrained weights are mounted read-only in the containers, which have
  no network access.
- A dataset is run only after `tools/check_reference_data.py` has confirmed that its images and
  splits are those of the original benchmark.

## 9. Comparison with the reference results

`tools/compare_results.py` pairs runs of `experiments/` and `experiments_v2/` with the
same dataset, method, mode, training size and seed. The tolerances were set before the
new runs and must not be adapted to their results:

| Method | AUROC, AU-PR (absolute) | FN, FP (images) | Threshold (relative) |
|---|---:|---:|---:|
| PatchCore, AnomalyDINO | 0.0005 | 0 | 0.1 % |
| RD++ | 0.005 | 3 | 10 % |
| SimpleNet | not judged | not judged | not judged |

They only mark differences. All differences are printed, also those within the
tolerance. SimpleNet has no tolerances: its reference results come from another
implementation, see [simplenet_implementation.md](simplenet_implementation.md).

The reference results in the repository have no `predictions.csv`; FN and FP are then derived
from the rounded precision and recall. Where that is ambiguous, the value is reported as
unverifiable and counts as a problem.

## Troubleshooting

| Message | Reason and solution |
|---|---|
| `belongs to another run (different …)` | Configuration, data or code changed since that run. Use another `--experiments-root` or move the old run away. |
| `contains an incomplete run` | A run was interrupted from outside. Move the directory away and start again. |
| `the GPU is not free` | Another process uses the GPU. The message names it. |
| `Docker image … not found` | Build the image with the printed command. |
| `expected … OK images, found …` | The dataset does not match the registry. |
| `is a symbolic link` | See the section on data in the [README](../README.md#data). |
