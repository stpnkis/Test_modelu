# Runbook for the benchmark computer in Brno

Procedure for repeating the benchmark with the new measurement of latency and memory.
Follow the steps in order and do not continue after a failed check. The new code has not
been run on a GPU yet; section 13 lists what is verified only here.

| Step | Duration |
|---|---|
| 1–4 Backup, code, data, GPU check | about 1 hour, depending on the disk |
| 5–6 Trial run on Bottle, comparison | about 45 minutes |
| 7 Repeatability on Casting | about 1.5 hours |
| 8 Check that PCB1 is the same as in the original benchmark | minutes |
| 9 Main benchmark of three methods, 54 runs | about 21 hours of fitting, plus scoring and profiling |
| 10 SimpleNet: tests, comparison with the original, 42 runs | step 10.4 measures it |

The durations are estimates from the fit times of the reference results (RTX 3090). SimpleNet
has a new implementation, so its old fit times do not apply. **It is not part of steps 5–9**
and gets its own steps in section 10, which start with a comparison with the original code.

## 0. Variables

Use `bash`. Adapt the first three paths and run this block in every new terminal:

```bash
export OLD=~/Test_modelu                      # existing checkout with datasets/ and experiments/
export NEW=~/Test_modelu_v2                   # new checkout, must not exist yet
export BACKUP=/mnt/backup/benchmark_2026      # another disk, if possible
export MODELS="patchcore rd_plus_plus simplenet anomalydino"   # images and backup
export METHODS="patchcore rd_plus_plus anomalydino"             # steps 5 to 9
export BRANCH=benchmark-v2
set -o pipefail
```

Start long runs in `tmux`, so that a lost connection does not stop them.

## 1. Backup

Nothing in `$OLD` is changed by this procedure. The backup protects it anyway.

```bash
mkdir -p "$BACKUP"
df -h "$BACKUP"
du -sh "$OLD/experiments" "$OLD/splits" "$OLD/datasets"

# State of the old checkout, including local changes
git -C "$OLD" rev-parse HEAD   | tee "$BACKUP/old_commit.txt"
git -C "$OLD" status --short   | tee "$BACKUP/old_status.txt"
git -C "$OLD" diff HEAD        > "$BACKUP/old_changes.patch"

# Results (with predictions.csv, which are not in git) and splits
tar -C "$OLD" -czf "$BACKUP/experiments.tar.gz" experiments
tar -C "$OLD" -czf "$BACKUP/splits.tar.gz" splits
```

Docker images and the DINOv2 cache. They contain the library versions of the reference
results and cannot be rebuilt identically:

```bash
for m in $MODELS; do
    docker image inspect -f '{{.RepoTags}} created {{.Created}} {{.Id}}' $m-$m
done | tee "$BACKUP/images.txt"
```

All four images must exist and be older than the reference results (17 April 2026).

```bash
for m in $MODELS; do
    docker tag $m-$m benchmark-reference/$m
    docker run --rm $m-$m pip freeze > "$BACKUP/pip_$m.txt"
done
docker save $(for m in $MODELS; do echo benchmark-reference/$m; done) \
    | gzip > "$BACKUP/images.tar.gz"
docker run --rm -v anomalydino_dino_hub_cache:/cache:ro anomalydino-anomalydino \
    tar -C /cache -czf - . > "$BACKUP/dino_hub_cache.tar.gz"
```

Check the archives:

```bash
for f in "$BACKUP"/*.tar.gz; do gzip -t "$f" && echo "ok $f"; done
sha256sum "$BACKUP"/* > "$BACKUP/SHA256SUMS"; ls -lh "$BACKUP"
```

**If an image is missing:** build it in step 2 and write that down. Its indirect
dependencies may differ from the reference, so a difference in step 6 can come from
there.

**Never run `docker compose build`, `docker system prune` or `docker volume prune` during
this procedure.** The only new image is `simplenet-official` in step 10.1. It has its own
name and does not change the others.

## 2. New checkout

Clone the branch into a new folder. Do not switch branches in the original checkout.

```bash
git clone -b $BRANCH https://github.com/stpnkis/Test_modelu.git "$NEW"
cd "$NEW"
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

python tools/ast_check.py | tail -n 1       # ... 0 problem(s). Replaced on purpose: ...
CUDA_VISIBLE_DEVICES= python -m pytest -q --ignore=tests/test_adapters.py
git status --short                          # empty
```

Do not edit files in `benchmark/`, `shared/` or `models/` from now on. Every change gives
a new fingerprint, and finished runs no longer match. Use command-line options instead,
e.g. `--gpu-display-limit-mb`.

Check that the new checkout uses the existing images:

```bash
for m in $MODELS; do
    name=$(docker compose -f models/$m/docker-compose.yml config --images)
    docker image inspect -f "$name {{.Id}}" "$name"
done
grep -o 'sha256:.*' "$BACKUP/images.txt"    # the same four IDs
```

## 3. Data

Hard links need no additional space, but require the same file system:

```bash
mkdir -p datasets
cp -alL "$OLD/datasets/." datasets/
```

If this fails with "Invalid cross-device link", use a bind mount (again after every
restart): `sudo mount --bind "$(realpath "$OLD/datasets")" datasets`

```bash
for d in bottle wood casting pcb1 can vial; do
    python benchmark/run.py --dataset $d --validate-only | tail -n 12 || echo "FAILED: $d"
done
df -h .      # at least 50 GB free for step 9
```

## 4. GPU check

```bash
nvidia-smi
python -c "from benchmark.gpu_guard import check_gpu_free; print(check_gpu_free(100))"
docker run --rm --gpus all patchcore-patchcore nvidia-smi -L
```

The second command prints the state of the GPU, or an error that names the processes in
the way.

- **Compute processes** (type `C` or `C+G`; browsers often have `C+G`): their owner has to
  end them. The benchmark does not start next to them, and there is no option to allow it.
- **Graphics processes** (type `G`) above 100 MiB: log out of the desktop, or stop it with
  `sudo systemctl isolate multi-user.target` (back with `graphical.target`). If that is not
  possible, note the usual value and set the limit slightly above it, e.g.
  `--gpu-display-limit-mb 300`. Use the same value for all runs.

Tell the other users that the GPU is reserved. **If somebody starts a computation during a
run, the run is stopped and has to be repeated.**

## 5. Trial run: Bottle, seed 42, three methods

```bash
mkdir -p ~/benchmark_logs
for m in $METHODS; do
    python benchmark/run.py --dataset bottle --model $m --seeds 42 \
        2>&1 | tee ~/benchmark_logs/bottle_42_$m.log || { echo "FAILED: $m"; break; }
done
```

The split must be the one of the reference results, if the old split still exists:

```bash
for part in train/ok val/ok test/ok test/nok; do
    diff <(ls "$OLD/splits/bottle/seed42/n159/$part") \
         <(ls "splits_v2/bottle/seed42/n159/$part") && echo "same images: $part"
done
```

Save this check as a file; it is needed again later:

```bash
cat > ~/check_runs.py <<'EOF'
"""Show for every run whether the GPU was free and the code unchanged."""
import json, pathlib, sys
bad = 0
for path in sorted(pathlib.Path(sys.argv[1]).glob("*/*/mode=*/n_train=*/seed=*/results.json")):
    result = json.loads(path.read_text())
    profile = json.loads(path.with_name("profile.json").read_text())
    gpu = [d["gpu_exclusivity"] for d in (result, profile)]
    env = result["environment"]
    ok = all(g["exclusive"] is True and g["own_max_memory_mb"] for g in gpu) and not env["git_dirty"]
    bad += not ok
    memory, latency = profile["memory"], profile["latency"]
    print("ok " if ok else "BAD", path.parent.relative_to(sys.argv[1]), env["git_sha"][:8],
          f"median {latency['median_ms']} ms, p95 {latency['p95_ms']} ms,",
          f"idle {memory['idle']['allocated_mb']}, peak {memory['peak']['allocated_mb']} MiB,",
          f"score difference {profile['score_check']['max_rel_difference']:.1e}")
print("problems:", bad)
EOF
python ~/check_runs.py experiments_v2
```

Expected: `problems: 0`. `BAD` means that the GPU was not verifiably free, that the own
container was not recognised (`own_max_memory_mb` is empty) or that the code was changed.
Look at `gpu_exclusivity` in the file concerned.

The peak memory must be at least the idle memory, and both should be clearly lower than
`gpu_peak_memory_mb` in `results.json` for PatchCore and AnomalyDINO.

## 6. Comparison with the reference

```bash
python tools/compare_results.py --reference "$OLD/experiments" \
    --dataset bottle --seed 42 --save-json docs/comparison_bottle_42.json
```

`$OLD/experiments` contains `predictions.csv`, so FN and FP are counted. Without the old
checkout, omit `--reference`; the values are then derived from the metrics in the
repository.

| Result | What to do |
|---|---|
| Exit code 0 | Continue. |
| PatchCore or AnomalyDINO different | **Stop.** They do not train a network, so data, image or code differ. Compare the split (step 5), the image IDs (step 2) and `pip freeze` with the backup. |
| RD++ different | Write it down and continue with step 7, which shows the normal spread. |

**Do not change the tolerances after seeing results.** A difference outside the tolerance
is reported as it is.

## 7. Repeatability: Casting, seed 42, twice

Shows how much two runs with the same seed differ on this computer:

```bash
for r in run1 run2; do
    for m in patchcore rd_plus_plus; do
        python benchmark/run.py --dataset casting --model $m --seeds 42 \
            --experiments-root experiments_v2_repeat/$r \
            2>&1 | tee ~/benchmark_logs/casting_42_${m}_$r.log || break 2
    done
done

# Difference between the two runs
python tools/compare_results.py --reference experiments_v2_repeat/run1 \
    --new experiments_v2_repeat/run2 --save-json docs/repeatability_casting_42.json

# Difference of both runs from the reference
for r in run1 run2; do
    python tools/compare_results.py --reference "$OLD/experiments" \
        --new experiments_v2_repeat/$r --save-json docs/comparison_casting_42_$r.json
done
python ~/check_runs.py experiments_v2_repeat/run1
python ~/check_runs.py experiments_v2_repeat/run2
```

Record the spread in this table and commit it together with the JSON files:

| Method | ΔAUROC | ΔAU-PR | ΔFN | ΔFP | Δthreshold | Median latency run 1 / run 2 |
|---|---|---|---|---|---|---|
| PatchCore | | | | | | |
| RD++ | | | | | | |

The spread helps to interpret differences from the reference. It does not change the
tolerances.

## 8. Check of PCB1 before its runs

PCB1 is computed with the same images as in the original benchmark. Nothing is aligned,
cropped or converted again. This check compares `datasets/pcb1` with the original checkout:

```bash
python tools/check_reference_data.py --original "$OLD" --dataset pcb1 \
    | tee ~/benchmark_logs/pcb1_check.txt
```

| Compared | With |
|---|---|
| Number, names, dimensions and SHA-256 of all images and masks | `$OLD/datasets/pcb1` |
| Images and order of train, val and test: 804 images with seeds 42, 1337, 2026, and 10, 25, 50, 100, 200 images with seed 42 | `$OLD/splits/pcb1` |
| Names of the test images | `predictions.csv` in `$OLD/experiments/pcb1` |

The last line has to be `pcb1: the same data.` with exit code 0. The outcome is stored in
`reference_check/data/pcb1.json`. **Without a passed check, `benchmark/run.py` refuses PCB1
with exit code 3 and does not start anything.** This is also the case if an image or split
changes afterwards. The other datasets are not affected.

If the check lists a `PROBLEM`:

- Do not edit the images or the JSON file. Leave PCB1 out, continue with the other datasets in
  section 9 and report the output.
- `the original split does not exist` means that the agreement cannot be shown. PCB1 stays
  refused in this case, too.
- When the cause is solved, repeat the check and then the commands for PCB1.

The check cannot see whether somebody replaced the images in `$OLD/datasets` after the first
benchmark in April 2026. It prints a `NOTE` if they are newer than the first result. The
comparison of PatchCore in section 9 shows whether the content is the same.

For the description of the data set, store its dimensions and mask values. This decides
nothing:

```bash
python tools/inspect_dataset.py --dataset pcb1 | tee ~/benchmark_logs/pcb1_inspection.txt
```

RD++ reached an AU-PRO of only 0.22–0.25 on PCB1. Open two or three images from `nok/` next
to their masks and write down whether the masks mark the defects. Do not change them.

## 9. PCB1 and the remaining datasets

PatchCore comes first, because it takes only about 17 minutes and hardly varies:

```bash
python benchmark/run.py --dataset pcb1 --model patchcore 2>&1 \
    | tee ~/benchmark_logs/pcb1_patchcore.log
python tools/compare_results.py --reference "$OLD/experiments" --dataset pcb1 --model patchcore
```

- `NOT STARTED: …`: PCB1 is refused, see section 8. Continue with the other datasets below.
- Results outside the tolerance: the images may have another content than in April 2026. Do not
  run the other methods on PCB1; report the comparison and continue with the other datasets.

Otherwise:

```bash
for m in rd_plus_plus anomalydino; do
    python benchmark/run.py --dataset pcb1 --model $m 2>&1 \
        | tee ~/benchmark_logs/pcb1_$m.log || break
done
python tools/compare_results.py --reference "$OLD/experiments" --dataset pcb1 \
    --save-json docs/comparison_pcb1.json
python ~/check_runs.py experiments_v2
```

Then the rest, also if PCB1 was refused. The finished Bottle runs with seed 42 are skipped:

```bash
for d in casting wood bottle can vial; do
    for m in $METHODS; do
        python benchmark/run.py --dataset $d --model $m 2>&1 \
            | tee ~/benchmark_logs/${d}_$m.log || break 2
    done
done
```

After an interruption, start the same command again. Finished runs are skipped.

Fit times of the reference results for three seeds, in minutes:

| Dataset | PatchCore | RD++ | AnomalyDINO |
|---|---:|---:|---:|
| Bottle | 1 | 67 | < 1 |
| Wood | 2 | 112 | < 1 |
| PCB1 | 17 | 448 | 1 |
| Casting | 4 | 119 | < 1 |
| Can | 6 | 318 | 1 |
| Vial | 3 | 164 | < 1 |

**Disk space:** about 35–40 GB, mostly saved detectors and RD++ checkpoints. When a
profile is finished, `detector.pt` is no longer needed for the benchmark; delete it only
if nobody needs the detector.

**Few-shot study** (optional). The largest level shares its directory with the main run,
so rebuild the summaries afterwards:

```bash
for m in $METHODS; do
    python benchmark/run.py --dataset bottle --model $m --mode fewshot || break
    python benchmark/run.py --dataset bottle --model $m --aggregate-only
done
```

## 10. SimpleNet

The implementation was replaced by one that equals the official code
([simplenet_implementation.md](simplenet_implementation.md)). Steps 10.1 and 10.2 show this
on the GPU. **Do not change the configuration, whatever the results are:** no other noise,
number of epochs or seed, and no reversed sign.

### 10.1 Image and tests on the GPU

The benchmark image `simplenet-simplenet` is used as it is: the new code needs no other
packages, and the source is mounted. The original code needs additional ones, so it gets an
image that is based on the benchmark image:

```bash
docker build -t simplenet-official -f third_party/simplenet_official.Dockerfile third_party
docker run --rm --gpus all simplenet-official python -c "import torch, torchvision; print(torch.__version__, torch.version.cuda, torchvision.__version__, torch.cuda.is_available())"
# 2.1.0 11.8 0.16.0 True

docker compose -f models/simplenet/docker-compose.yml run --rm -T \
    -v "$PWD:/repo:ro" -w /repo -e SIMPLENET_TEST_DEVICE=cuda simplenet \
    bash -c "pip install -q --target /tmp/pytest pytest && PYTHONPATH=/tmp/pytest \
        python -m pytest -q -s -p no:cacheprovider tests/test_simplenet_official.py" \
    | tee docs/simplenet_gpu_tests.txt
```

All tests have to pass; the lines `[measured]` show the differences from the original. If a
test fails, stop and look for the cause. Do not raise the limits.

### 10.2 Comparison with the original on MVTec AD

Needs MVTec AD in its original structure (`<category>/train/good`, `test`, `ground_truth`)
with the categories Wood, Screw and Pill. The data in `datasets/` cannot be used, because
their images are arranged differently. Screw and Pill are not part of the benchmark; Bottle
is not used, because even the earlier faulty variant reached 0.998 there.

```bash
export MVTEC=/path/to/mvtec_anomaly_detection
python tools/simplenet_check.py official --data "$MVTEC"
python tools/simplenet_check.py new --data "$MVTEC"
python tools/simplenet_check.py compare | tee docs/simplenet_reference_check.txt
```

Both use the official split, input 329/288, seed 0 and the configuration of `run.sh`. The
original code additionally computes PRO on one CPU core after every fourth epoch; expect about
20 minutes for this per 160 test images, in addition to the training. An interrupted command
continues with the next category. After an interruption of `official`, first move
`reference_check/official/<category>/output` away.

| Column | Meaning |
|---|---|
| `official`, `new` | AUROC after the last epoch. **Criterion: difference up to 0.01 in every category.** |
| `official max`, `new max` | highest of 40 tests; the original reports this value, selected with test data |
| `paper` | published value (Wood 100, Screw 98.2, Pill 99.0 %), for orientation only |

**If the criterion is not met, the benchmark runs are not started** (`run` refuses it). Report
the table and the JSON files from `reference_check/` and look for the cause. Do not change the
criterion.

### 10.3 Repeatability: Casting, seed 42, twice

```bash
for r in run1 run2; do
    python benchmark/run.py --dataset casting --model simplenet --seeds 42 \
        --experiments-root experiments_v2_repeat/$r \
        2>&1 | tee ~/benchmark_logs/casting_42_simplenet_$r.log || break
done
python tools/compare_results.py --reference experiments_v2_repeat/run1 \
    --new experiments_v2_repeat/run2 --model simplenet \
    --save-json docs/repeatability_casting_42_simplenet.json
```

The differences are shown without a judgement. Add them to the table in section 7.

### 10.4 Estimate of the duration

```bash
python tools/simplenet_check.py estimate
```

Trains two epochs on every dataset, measures the second one and calculates the time for all
runs. Nothing is stored in `experiments_v2/`. PCB1 is left out if section 8 was not passed.

### 10.5 All 42 runs

12 main runs (Bottle, Wood, PCB1, Casting), 6 on MVTec AD 2 (Can, Vial) and 24 with fewer
training images. The list comes from the existing results in `experiments/`:

```bash
python tools/simplenet_check.py run --dry-run      # list only
python tools/simplenet_check.py run 2>&1 | tee ~/benchmark_logs/simplenet.log
```

Finish section 8 first, because PCB1 is included. If its check was not passed, its 8 runs are
left out, all others are run, and the command ends with exit code 3 and `NOT RUN: pcb1`. After
an interruption, start the same command again; finished runs are skipped. The reference results come from the earlier variant,
so the comparison only shows how much changes:

```bash
python tools/compare_results.py --reference "$OLD/experiments" --model simplenet \
    --save-json docs/comparison_simplenet.json
```

**Report every AUROC below 0.5.** It is a valid result; the sign and the configuration stay
as they are.

### 10.6 Optional, after all runs: AUROC during the training

```bash
python tools/simplenet_check.py curve
```

Repeats the training with seed 42 and tests after every fourth epoch. This only explains the
difference from published values, which are selected with test data. It must not influence any
result, and the command refuses to start before all 42 runs are finished (without a refused
PCB1).

## 11. Final check and storage

```bash
python ~/check_runs.py experiments_v2                      # problems: 0
python tools/compare_results.py --reference "$OLD/experiments" \
    --save-json docs/comparison_all.json | tee ~/benchmark_logs/comparison_all.txt
ls -d experiments_v2/*/*/mode=*/n_train=*/seed=*/results.json | wc -l    # 96: 3 x 18 and 42 of SimpleNet; 79 without PCB1
git status --short experiments                             # empty
grep -rlE '/(home|Users|root)/' experiments_v2 --include='*.json' --include='*.csv'   # nothing

git add experiments_v2 experiments_v2_repeat reference_check docs
git status --short | head
git commit -m "Add results of the repeated benchmark"
tar -czf "$BACKUP/experiments_v2.tar.gz" experiments_v2 experiments_v2_repeat reference_check
```

`git add` takes only `results.json`, `predictions.csv`, `profile.json`, `detector.json`,
`training_log.csv`, `summary.json` and the JSON files of `reference_check/`; detectors and
checkpoints are ignored. Do not push before the results have been reviewed.

## 12. Problems

| Situation | Solution |
|---|---|
| `Run not started, the GPU is not free` | See step 4. |
| `Run stopped, foreign compute process` | The unfinished run is in `experiments_v2/_aborted/`, the reason in `aborted.json`. Free the GPU and start the same command again. |
| `Container exited with code …` | The remaining seeds of this method are skipped, other methods continue. Read the log, then start the same command again. |
| `ScoreMismatchError` during profiling | The saved detector gives other scores than the original run, so no profile is stored. Do not raise the tolerance; report the values from the log. |
| `belongs to another run (different code)` | A file in `benchmark/`, `shared/` or `models/` was changed. Undo it (`git diff`), or use another `--experiments-root`. |
| `contains an incomplete run` | Happens after a power failure. `mkdir -p experiments_v2/_aborted && mv <directory> experiments_v2/_aborted/`, then start again. |
| Profile only has to be repeated | Move `profile.json` out of the run directory and start the same command; training is not repeated. |
| `The runs are not started: …` (SimpleNet) | See step 10.2. If the implementation changed after the comparison, repeat `new` and `compare`: move `reference_check/new` away first. |
| `NOT STARTED: pcb1 …`, exit code 3 | The images or splits are not confirmed to be the original ones, see section 8. Other datasets can be run. |
| Container cannot download weights | The containers need internet access at the start of every run. |
| `exclusive` is `null` | A query of nvidia-smi failed. Repeat the run if its latency is to be published. |

## 13. What can only be verified here

- [ ] The images with the reference library versions exist and still run (steps 1, 2).
- [ ] PatchCore, RD++ and AnomalyDINO reproduce the reference within the tolerances on the
      GPU (steps 6, 9). Without a GPU, equality was shown only on the CPU with random
      weights and artificial images.
- [ ] SimpleNet equals the official code on the GPU and on MVTec AD (steps 10.1, 10.2).
- [ ] The image `simplenet-official` can be built and runs the original code (step 10.1).
      Its package versions were tested without a container.
- [ ] Duration and spread of SimpleNet (steps 10.3, 10.4).
- [ ] Saved detectors give the same scores after loading on the GPU (step 5).
- [ ] The own container is recognised, and real `nvidia-smi` output is read correctly
      (step 5, `own_max_memory_mb`). Only simulated output was tested.
- [ ] The guard stops a run for a real foreign process. Optional test: start any small
      CUDA program during a run of AnomalyDINO; the run has to stop and appear in
      `_aborted/`.
- [ ] Latency and memory values are plausible and repeatable (steps 5, 7).
- [ ] The local data are the same as for the reference: the split of Bottle (step 5), all
      images and splits of PCB1 (step 8), and the results of PatchCore (steps 6, 9).
- [ ] The masks of PCB1 fit the images (step 8).
- [ ] Containers work with read-only datasets and splits (step 5).
