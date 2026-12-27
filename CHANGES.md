# Changes

Differences between this version and the original one, commit
`60789545d65cfc14fedf7bcc4e612bedb6d870ad` (branch `velke-zmeny`). All changes are on the
branch `benchmark-v2`.

**Nothing has been run on a GPU or with the real datasets yet.** What this means is
listed under [Not verified](#not-verified).

## What changed

### SimpleNet replaced

- The earlier variant differed from the published method in many points. It was replaced by an
  implementation that equals the official code in the configuration of its `run.sh`. The only
  intended deviations are the last epoch instead of a selection with test data, and the common
  input size. See [docs/simplenet_implementation.md](docs/simplenet_implementation.md).
- **New SimpleNet results are not comparable with the ones in `experiments/`.** They have no
  tolerances any more; `tools/compare_results.py` shows the differences without judging them.
- The earlier variant is in `archive/simplenet_custom/`. `tools/ast_check.py` compares it there
  with the original commit and lists the new files as replaced on purpose.
- Official files in `third_party/simplenet_official/`, unmodified and only used for comparison.
- `results.json` contains all hyperparameters, the official commit and the name of the
  implementation. `training_log.csv` contains loss, `p_true` and `p_fake` of every epoch.
  `aupro_reason` says that the anomaly map was not evaluated.
- The options `--epochs` and `--backbone` of the SimpleNet script were removed, because the
  configuration is fixed. The benchmark never used them.
- Profiling: if a method has negative scores, the check of the loaded detector is relative to
  the largest score, because scores of SimpleNet can be close to zero. Nothing changes for
  methods with positive scores.
- `tools/simplenet_check.py` compares with the original on MVTec AD.
  `tools/simplenet_mutation_check.py` checks the tests.
- The orchestrator starts SimpleNet only after this comparison has passed, for every command.
  The criterion is a difference of the AUROC of at most 0.01. For a category that exceeds it, a
  second run of the original code decides
  ([rule](docs/simplenet_implementation.md#verification)).

### Unattended operation

- `tools/brno.py` with the commands `preflight`, `smoke`, `run` and `status` checks the
  computer, makes a short trial and works through all planned runs. A failed run does not stop
  the others, an occupied GPU only delays them, and the same command continues after an
  interruption. The rules are in the [runbook](docs/BRNO_RUNBOOK.md#b-rules-of-the-queue).
- Pretrained weights are downloaded once into `container_cache/`. Their SHA-256 is checked
  before every run and stored in `results.json` (`pretrained_weights`). Containers of runs have
  no network, and **the fit time contains no download any more**. Dockerfiles and requirements
  are unchanged.
- Ctrl+C, `kill` and a closed terminal stop the container, too. The output of a container can
  be written to a file.
- A damaged JSON file is reported with its path.

### Protection of existing data

- New runs write to `experiments_v2/` and `splits_v2/`. The directories `experiments/`
  and `splits/` are refused as output.
- An existing split is no longer deleted. A different split is an error, unless
  `--overwrite-splits` is given.
- Finished runs are skipped only if their fingerprint matches. Any mismatch is an error
  before the first run starts.
- Failed and stopped runs are set aside in `_aborted/` with the reason.
- All six datasets are run only with the images and splits of the original benchmark.
  `tools/check_reference_data.py` compares them with the original checkout;
  `benchmark/run.py` refuses a dataset with exit code 3 until its check has passed, and again
  if the data change. Other datasets are not affected. If an original split no longer exists,
  the test images in the original `predictions.csv` are sufficient, except for PCB1.
- Splits are mounted read-only in the containers, as the datasets already were. `.git` is no
  longer mounted.

### Traceability

- Split manifests contain SHA-256, width and height of every image and one digest of the
  whole dataset. The file order is unchanged.
- `results.json` additionally contains `fingerprint`, `gpu_exclusivity` and, in
  `environment`, `git_dirty` and `docker_image_id`. All original fields keep their names and
  meaning; `git_sha` now contains the real commit instead of "unknown".
- The code part of the fingerprint is a hash of the files, including `config.yaml`,
  Dockerfile, requirements and compose file. The commit is stored next to it.
- PCB1 is labelled `positional_holdout` instead of `official_test`. The selected images are
  the same.
- `predictions.csv` of new runs is versioned. Every run is checked for home directories in
  its result files.

### Latency and memory

- The GPU has to be free before a run and is watched during it. A foreign compute process
  prevents a start and **also stops a run that is already in progress**.
- Each run saves the finished detector. A new process loads it, checks that it reproduces
  the original scores, and measures latency and memory (`profile.json`).
- The measured operation is the same for all methods: from the preprocessed tensor on the
  GPU to the finished image score, including the smoothing of RD++ and the aggregation of
  SimpleNet.
- 500 instead of 30 measured iterations; mean, standard deviation, median and 95th
  percentile; idle and peak memory, both allocated and reserved.
- `summary.json` and the printed table contain the averaged new values. The original
  `runtime` block stays in `results.json` for comparison only.

### Tools

| Tool | Purpose |
|---|---|
| `tools/brno.py` | checks, trial run, queue and status for the benchmark computer |
| `tools/model_weights.py` | fills the cache of pretrained weights |
| `tools/compare_results.py` | compares runs with the reference, tolerances per method |
| `tools/ast_check.py` | proves that the computation code equals the original |
| `tools/inspect_dataset.py` | dimensions, masks and alignment of a dataset |
| `tools/check_reference_data.py` | comparison of images and splits with the original benchmark |
| `tools/simplenet_check.py` | comparison with the official SimpleNet, estimate, 42 runs |
| `tools/simplenet_mutation_check.py` | shows that the SimpleNet tests notice typical errors |
| `tools/fewshot_report.py` | moved from `benchmark/`; reads `experiments_v2` by default |

### Command line and configuration

- Removed `--config`: the fingerprint covers exactly one configuration file.
- Removed `--few-shot`; use `--mode fewshot`.
- New: `--experiments-root`, `--splits-root`, `--overwrite-splits`,
  `--gpu-display-limit-mb`.
- Removed configuration keys that no code read: `dataset_id`, `image_size`,
  `batch_size_eval`, `warmup_iterations`, `measured_iterations`. Also removed
  `datasets_root`: the containers always mount `datasets/`, so no other value worked.

### Repository

- Old logs, working reports and the unused script `models/patchcore/src/train.py` are in
  `archive/`. Nothing was deleted.
- Removed dead code: `validate_dataset_counts` in `shared/dataset_registry.py`. It had no
  caller, and the split functions check the same counts.
- Documentation rewritten and checked against the code. Corrected among others: threshold
  quantile 0.98 (was 0.99), ResNet-50 for PatchCore (was WideResNet-50-2), ViT-S/14 for
  AnomalyDINO (was ViT-B/14), input size 224 for RD++ and SimpleNet (was 256).
- Origin and licences of adopted code in `THIRD_PARTY_NOTICES.md`.
- Code formatted with ruff; comments and docstrings shortened.

## What provably did not change

| Claim | Evidence |
|---|---|
| Computation code: training, architectures, preprocessing, threshold, metrics, seeds | `tools/ast_check.py`: 12 of 19 files have the same syntax tree as the original (docstrings ignored). The 26 differences in the other files are listed below. |
| Selection and order of images | `tests/test_split_reference.py`: original and new code create the same splits for all six datasets, seeds 42, 1337 and 2026, on artificial images with the real file counts |
| Scores, threshold and metrics of PatchCore, RD++ and AnomalyDINO | `tests/test_adapters.py`: original and new code give byte-identical `predictions.csv` and equal metrics, on the CPU with the library versions of the containers, random weights and artificial images |
| Dockerfiles | same instructions, only comments differ |
| Library versions | `models/*/requirements.txt` are unchanged |
| Reference results | `git diff 6078954 -- experiments` is empty |
| Code of the earlier SimpleNet | `tools/ast_check.py` compares the files in `archive/simplenet_custom/` |
| Original tests | the original test files run unmodified against the new code: 190 passed, 1 skipped, as before |

In the original test files, only imports were sorted and unused ones removed. No expectation
was changed. `tests/test_adapters.py`, which was added on `benchmark-v2`, no longer compares
SimpleNet with the original version, because the new implementation has to give other scores.

### Differences in the syntax tree

A difference is accepted only if it matches a reviewed entry in `tools/ast_approved.json`.

| Place | Difference and reason |
|---|---|
| `models/*/src/run_benchmark.py`: `main` (4×) | One call after the last statement of the run: stores the finished detector for the separate profiling step. |
| `models/*/src/run_benchmark.py`: imports (4×) | Import of save_detector. |
| `shared/dataset_registry.py`: `validate_dataset_counts` | Dead code: no caller or test in the repository. The split functions check the same counts. |
| `shared/dataset_registry.py`: module level | Only the pcb1 split_policy label: official_test -> positional_holdout. tests/test_split_reference.py checks that nothing else differs. |
| `shared/results_io.py`: `_get_git_sha` | Uses the commit determined on the host; git is not available in the container. |
| `shared/results_io.py`: `save_results` | Adds git_dirty, docker_image_id and fingerprint. All original fields keep their names and meaning. |
| `shared/results_io.py`: module level | Import of os and names of the result files. |
| `shared/results_io.py`: `write_json` | Writes a JSON file atomically. |
| `shared/results_io.py`: `_get_provenance` | Reads the provenance passed by the host. |
| `shared/results_io.py`: `get_environment_record` | Environment and fingerprint blocks shared by results.json and profile.json. |
| `shared/split_manager.py`: `create_split` | New overwrite parameter, and positional_holdout uses the same function as before. The selection of images is unchanged (tests/test_split_reference.py). |
| `shared/split_manager.py`: `_create_split_official_test` | Passes overwrite and the policy label on; log texts no longer call the positional PCB1 split official. |
| `shared/split_manager.py`: `_create_split_custom_holdout` | Passes overwrite on. |
| `shared/split_manager.py`: `_create_split_fixed_official` | Passes overwrite on. |
| `shared/split_manager.py`: `_write_split` | Builds the split in a staging directory, never replaces a different split silently, and adds fingerprints to the manifest. |
| `shared/split_manager.py`: module level | Import of the fingerprint functions and one constant. |
| `shared/split_manager.py`: `SplitExistsError` | Error for an existing split with different content. |
| `shared/split_manager.py`: `_split_content` | Helper that compares the files of two splits. |
| `shared/split_manager.py`: `_same_split` | Helper that compares an existing split with a new one. |
| `shared/split_manager.py`: `_publish_split` | Moves a finished split into place without replacing a different one. |

### Left as it was on purpose

- Unused imports and variables in the computation code. Removing them would change the
  syntax tree without any benefit for the results.
- Comments in `models/*/requirements.txt` that mention a GTX 1080. The reference results come
  from an RTX 3090. A change of these files would make Docker install all packages again,
  with possibly newer indirect dependencies.

## Not verified

Can only be checked on the benchmark computer; the procedure is in
[docs/BRNO_RUNBOOK.md](docs/BRNO_RUNBOOK.md):

- Agreement with the reference results on a GPU with the real data and weights. For the
  trained method RD++, exact equality is not expected.
- SimpleNet on a GPU and on real data: the comparison with the original on MVTec AD, the
  duration and the spread between runs. The image for the original code has not been built;
  its package versions were tested without a container.
- Latency and memory values, and loading of the saved detectors on a GPU.
- The GPU check with real `nvidia-smi` output. The tests use simulated output.
- The complete run with real containers. The tests replace the `docker` command. Starting,
  stopping and time limit of a container were tried with real Docker, but with another image
  and without a GPU.
- Whether the local images and splits are those of the original benchmark, and whether the
  masks fit.

Known limitations of the benchmark itself are listed in the
[README](README.md#known-limitations).
