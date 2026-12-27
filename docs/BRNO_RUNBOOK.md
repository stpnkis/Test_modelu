# Runbook for the benchmark computer in Brno

Procedure for repeating the benchmark with the new measurement of latency and memory.
Follow the steps in order and do not continue after a failed check. The new code has not
been run on a GPU yet; section 12 lists what is verified only here.

| Step | Duration |
|---|---|
| 1–4 Backup, code, data, GPU check | about 1 hour, depending on the disk |
| 5–6 Trial run on Bottle, comparison | about 45 minutes |
| 7 Repeatability on Casting | about 1.5 hours |
| 8 Check of PCB1 | minutes |
| 9 Main benchmark, 72 runs | about 24 hours of fitting, plus scoring and profiling |

The durations are estimates from the fit times of the reference results (RTX 3090).

## 0. Variables

Use `bash`. Adapt the first three paths and run this block in every new terminal:

```bash
export OLD=~/Test_modelu                      # existing checkout with datasets/ and experiments/
export NEW=~/Test_modelu_v2                   # new checkout, must not exist yet
export BACKUP=/mnt/backup/benchmark_2026      # another disk, if possible
export MODELS="patchcore rd_plus_plus simplenet anomalydino"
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
this procedure.**

## 2. New checkout

The branch `benchmark-v2` is not on GitHub. Transfer it as a file. On the computer with
the branch:

```bash
git -C Test_modelu_v2 bundle create "$PWD/benchmark-v2.bundle" benchmark-v2
```

Copy the file to Brno, then:

```bash
git clone -b benchmark-v2 benchmark-v2.bundle "$NEW"
cd "$NEW"
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

python tools/ast_check.py | tail -n 1       # ... 0 problem(s).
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

## 5. Trial run: Bottle, seed 42, all methods

```bash
mkdir -p ~/benchmark_logs
python benchmark/run.py --dataset bottle --all-models --seeds 42 \
    2>&1 | tee ~/benchmark_logs/bottle_42.log
echo "exit code ${PIPESTATUS[0]}"           # 0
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
| RD++ or SimpleNet different | Write it down and continue with step 7, which shows the normal spread. |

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

PCB1 is to be run with aligned images. The written report of the first benchmark, however,
says that no geometric alignment was used. Find out which version `datasets/pcb1` contains:

```bash
python tools/inspect_dataset.py --dataset pcb1 --mean-image /tmp/pcb1_mean.png \
    | tee ~/benchmark_logs/pcb1_inspection.txt
```

Compare the dimensions with an original copy of VisA. The tool expects the directory
names of this benchmark, so create a view with links first:

```bash
export VISA=/path/to/VisA/pcb1/Data            # original data set
mkdir -p /tmp/visa_pcb1
ln -sfn "$VISA/Images/Normal"  /tmp/visa_pcb1/ok
ln -sfn "$VISA/Images/Anomaly" /tmp/visa_pcb1/nok
ln -sfn "$VISA/Masks/Anomaly"  /tmp/visa_pcb1/masks
python tools/inspect_dataset.py --dataset pcb1 --other /tmp/visa_pcb1
```

| Check | Aligned data | Reason to stop |
|---|---|---|
| Shift between the OK images | close to 0 % | several percent or more |
| Mean image `/tmp/pcb1_mean.png` | components recognisable | blurred board |
| Dimensions | the same for all images of `ok`, `nok` and `masks` | masks and images differ |
| Mask values | background 0 and one or more defect values | only 0, or empty masks |

Different dimensions than in the original VisA are expected if the images were cropped
during the alignment. Write both down. Identical dimensions and a clear shift mean that
these are the original, unaligned images.

**If the data are not aligned, do not start PCB1.** Decide first which version is to be
used: the reference results were computed with the data in `$OLD/datasets/pcb1`. With
other images, the comparison with the reference is no longer valid, and the results need
their own `--experiments-root` and `--splits-root`.

RD++ reached an AU-PRO of only 0.22–0.25 on PCB1. Open two or three images from `nok/` next
to their masks and check that the masks mark the defects.

## 9. PCB1 and the remaining datasets

```bash
python benchmark/run.py --dataset pcb1 --all-models 2>&1 | tee ~/benchmark_logs/pcb1.log
python tools/compare_results.py --reference "$OLD/experiments" --dataset pcb1 \
    --save-json docs/comparison_pcb1.json
python ~/check_runs.py experiments_v2
```

Then the rest. The finished Bottle runs with seed 42 are skipped:

```bash
for d in casting wood bottle can vial; do
    python benchmark/run.py --dataset $d --all-models 2>&1 \
        | tee ~/benchmark_logs/$d.log || break
done
```

After an interruption, start the same command again. Finished runs are skipped.

Fit times of the reference results for three seeds, in minutes:

| Dataset | PatchCore | RD++ | SimpleNet | AnomalyDINO |
|---|---:|---:|---:|---:|
| Bottle | 1 | 67 | 13 | < 1 |
| Wood | 2 | 112 | 14 | < 1 |
| PCB1 | 17 | 448 | 37 | 1 |
| Casting | 4 | 119 | 23 | < 1 |
| Can | 6 | 318 | 34 | 1 |
| Vial | 3 | 164 | 21 | < 1 |

**Disk space:** about 35–40 GB, mostly saved detectors and RD++ checkpoints. When a
profile is finished, `detector.pt` is no longer needed for the benchmark; delete it only
if nobody needs the detector.

**Few-shot study** (optional). The largest level shares its directory with the main run,
so rebuild the summaries afterwards:

```bash
python benchmark/run.py --dataset bottle --all-models --mode fewshot
python benchmark/run.py --dataset bottle --all-models --aggregate-only
```

## 10. Final check and storage

```bash
python ~/check_runs.py experiments_v2                      # problems: 0
python tools/compare_results.py --reference "$OLD/experiments" \
    --save-json docs/comparison_all.json | tee ~/benchmark_logs/comparison_all.txt
ls -d experiments_v2/*/*/mode=*/n_train=*/seed=*/results.json | wc -l    # 72 without few-shot
git status --short experiments                             # empty
grep -rlE '/(home|Users|root)/' experiments_v2 --include='*.json' --include='*.csv'   # nothing

git add experiments_v2 experiments_v2_repeat docs
git status --short | head
git commit -m "Add results of the repeated benchmark"
tar -czf "$BACKUP/experiments_v2.tar.gz" experiments_v2 experiments_v2_repeat
```

`git add` takes only `results.json`, `predictions.csv`, `profile.json`, `detector.json` and
`summary.json`; detectors and checkpoints are ignored. Do not push before the results
have been reviewed.

## 11. Problems

| Situation | Solution |
|---|---|
| `Run not started, the GPU is not free` | See step 4. |
| `Run stopped, foreign compute process` | The unfinished run is in `experiments_v2/_aborted/`, the reason in `aborted.json`. Free the GPU and start the same command again. |
| `Container exited with code …` | The remaining seeds of this method are skipped, other methods continue. Read the log, then start the same command again. |
| `ScoreMismatchError` during profiling | The saved detector gives other scores than the original run, so no profile is stored. Do not raise the tolerance; report the values from the log. |
| `belongs to another run (different code)` | A file in `benchmark/`, `shared/` or `models/` was changed. Undo it (`git diff`), or use another `--experiments-root`. |
| `contains an incomplete run` | Happens after a power failure. `mkdir -p experiments_v2/_aborted && mv <directory> experiments_v2/_aborted/`, then start again. |
| Profile only has to be repeated | Move `profile.json` out of the run directory and start the same command; training is not repeated. |
| Container cannot download weights | The containers need internet access at the start of every run. |
| `exclusive` is `null` | A query of nvidia-smi failed. Repeat the run if its latency is to be published. |

## 12. What can only be verified here

- [ ] The images with the reference library versions exist and still run (steps 1, 2).
- [ ] All methods reproduce the reference within the tolerances on the GPU (steps 6, 9).
      Without a GPU, equality was shown only on the CPU with random weights and artificial
      images.
- [ ] Saved detectors give the same scores after loading on the GPU (step 5).
- [ ] The own container is recognised, and real `nvidia-smi` output is read correctly
      (step 5, `own_max_memory_mb`). Only simulated output was tested.
- [ ] The guard stops a run for a real foreign process. Optional test: start any small
      CUDA program during a run of AnomalyDINO; the run has to stop and appear in
      `_aborted/`.
- [ ] Latency and memory values are plausible and repeatable (steps 5, 7).
- [ ] The local data are the same as for the reference, and PCB1 is aligned (steps 5, 8).
- [ ] The masks of PCB1 fit the images (step 8).
- [ ] Containers work with read-only datasets and splits (step 5).
