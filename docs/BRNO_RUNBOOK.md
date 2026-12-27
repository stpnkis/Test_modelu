# Runbook for the benchmark computer in Brno

**Before the visit:** have MVTec AD ready in its original structure (Wood, Screw, Pill), and
reserve the GPU for about two days. On the computer, 60 GB must be free next to the old
datasets, and internet access is needed until step 3 has passed.

**1. Backup and code** (`bash`; adapt the first three paths)

```bash
export OLD=~/Test_modelu MVTEC=~/mvtec_anomaly_detection BACKUP=/mnt/backup/benchmark_2026
export MODELS="patchcore rd_plus_plus simplenet anomalydino"
mkdir -p "$BACKUP" && tar -C "$OLD" -czf "$BACKUP/results.tar.gz" experiments splits
for m in $MODELS; do docker tag $m-$m benchmark-reference/$m; done
docker images --no-trunc | grep benchmark-reference | tee "$BACKUP/images.txt"    # 4 lines

git clone -b benchmark-v2 https://github.com/stpnkis/Test_modelu.git ~/Test_modelu_v2
cd ~/Test_modelu_v2 && python3 -m venv .venv && source .venv/bin/activate
pip install numpy pyyaml pillow      # enough for the benchmark; the tests need requirements.txt
mkdir -p datasets && cp -alL "$OLD/datasets/." datasets/      # links, no additional space
docker build -t simplenet-official -f third_party/simplenet_official.Dockerfile third_party
```

**2. Start `tmux`** in the same terminal, then `cd ~/Test_modelu_v2 && source .venv/bin/activate`.

**3. Check, short trial, start.** Continue only after `READY`.

```bash
python tools/brno.py preflight --original "$OLD" --mvtec "$MVTEC"
python tools/brno.py smoke          # up to 15 minutes
python tools/brno.py run            # leave tmux with Ctrl+B, D
```

**4. At any time, also from another terminal:** `python tools/brno.py status`

| What you see | What to do |
|---|---|
| `ERROR` in `preflight` or `smoke` | Follow the line `->` below it and repeat the command. With `Blocks only: …`, you can also go on without this part. |
| `WAITING` | Somebody uses the GPU. Nothing to do; the queue tries again every 5 minutes for up to 12 hours. |
| `stopped`, `INTERRUPTED`, restart of the computer | `python tools/brno.py run` continues. |
| `Failed` | Was tried twice. Read `brno_state/run.log`; `run` tries it again. |
| `ON HOLD` | PatchCore or AnomalyDINO differs from the reference, so data, image, weights or code differ. Do not change the tolerances; see [appendix C](#c-problems). |
| `simplenet compare` failed | SimpleNet is left out. Do not change its configuration or the criterion; keep `reference_check/`. |

Never edit files in `benchmark/`, `shared/`, `models/` or `tools/` after step 3, and never run
`docker compose build` or `docker system prune`.

**5. At the end**

```bash
python tools/brno.py status                          # nothing failed, postponed or omitted
git status --short experiments                       # empty
grep -rlE '/(home|Users|root)/' experiments_v2* reference_check --include='*.json' --include='*.csv'  # empty
git add experiments_v2* reference_check && git commit -m "Add results of the repeated benchmark"
tar -czf "$BACKUP/new_results.tar.gz" experiments_v2* reference_check brno_state
```

Do not push before the results have been reviewed.

---

# Appendices

## A. What the commands do

**`preflight`** trains nothing. It checks the commit and the computation code, the images and
the library versions in them, the GPU from every image, leftover containers, writing from the
containers, disk space, all six datasets against `$OLD`, masks and MVTec AD. It fills
`container_cache/` with the pretrained weights and proves that every network loads without
network access. For AnomalyDINO, it takes the DINOv2 files from the Docker volume of the
original benchmark, if that still exists.

If the desktop needs more than 100 MiB of the GPU, stop it with
`sudo systemctl isolate multi-user.target`, or add `--gpu-display-limit-mb 300`. The later
commands use the same limit.

**`smoke`** runs PatchCore, AnomalyDINO and RD++ on Bottle with 10 images and seed 42,
including the profile, and compares them with the reference. SimpleNet is trained for two
epochs, and its saved detector has to give the same scores. RD++ outside the tolerance is only
a warning, because its training is not exactly repeatable.

**`run`** refuses to start before both have passed for the current code and images.

| Phase | Content | Runs | Expected |
|---|---|---:|---:|
| 1 | PatchCore and AnomalyDINO, main datasets, comparison with the reference | 24 | 1.0 h |
| 2 | SimpleNet: tests on the GPU, comparison with the official code, main datasets | 12 | 5.4 h* |
| 3 | RD++, main datasets, PCB1 first | 12 | 12.7 h |
| 4 | Repeatability: Casting, seed 42, every method once more | 4 | 1.0 h |
| 5 | SimpleNet: 24 runs with fewer training images, 6 on MVTec AD 2 | 30 | 2.6 h* |
| 6 | PatchCore, AnomalyDINO and RD++ on MVTec AD 2 | 18 | 8.7 h |

The times are the fit times of the reference results (RTX 3090) plus an assumed 90 seconds per
run for start, scoring and profiling. *Nobody has measured the new SimpleNet yet; these are
rough estimates. After `smoke`, `status` calculates with its measured speed.

`run --until 3` leaves out phases 4 to 6; `--until 4` and `--until 5` work in the same way. A
later `run` adds the missing phases.

**The other 87 runs of the first benchmark are not repeated:** PatchCore, RD++ and AnomalyDINO
with fewer training images or with the preprocessing `high_accuracy`. Their detection results
remain valid, because the computation code is the same (`tools/ast_check.py`,
`tests/test_adapters.py`). Their old latency and memory values must not be used.

## B. Rules of the queue

- A failed run is recorded, and the next one starts. Failed runs are repeated once at the end.
- If somebody starts a computation on the GPU, the current container is stopped, its results
  are moved to `experiments_v2/_aborted/`, and the run is repeated when the GPU is free.
- If PatchCore or AnomalyDINO is outside the tolerance on a dataset, all other runs of this
  dataset are postponed. Other datasets continue. RD++ outside the tolerance is only recorded.
- Below 10 GB of free space, or if the code changes, the queue stops before the next run.
- One container may take up to 12 hours.
- Ctrl+C stops the container as well. After a hard interruption, the next `run` first stops the
  container of the interrupted queue. It does not touch containers of other commands, but waits
  until they end.

**SimpleNet** runs only after a passed comparison with the official code on Wood, Screw and
Pill (official split, input 329/288, seed 0). The orchestrator checks this, so it also applies
to `benchmark/run.py`. The rules were fixed before the first run:

1. The tests on the GPU pass.
2. The AUROC after the last epoch differs by at most 0.01 in every category.
3. If a category exceeds this, the official code is run once more with the same seed. The
   category passes with a note if the two official runs differ from each other by at least as
   much as the new implementation from the first one. Otherwise it fails.

All values are stored in `reference_check/summary.json`. An AUROC below 0.5 is a valid result
and has to be reported; the sign and the configuration stay as they are.

**Files**

| Path | Content |
|---|---|
| `experiments_v2/`, `experiments_v2_repeat/` | main results, second runs of phase 4 |
| `experiments_v2_smoke/` | results of `smoke`, not part of the benchmark |
| `reference_check/` | data checks, comparison of SimpleNet, `comparison_with_reference.json`, `repeatability_casting_42.json` |
| `brno_state/run.log`, `status.json` | complete log and state of the queue, not versioned |
| `container_cache/` | pretrained weights, not versioned |

**Disk space:** about 45 GB for all phases, calculated from the sizes of the saved files: RD++
0.9 GB per run, the memory banks of AnomalyDINO up to 1.4 GB. Do not delete the detectors of
RD++; they allow a new profile without training.

## C. Problems

| Message | Solution |
|---|---|
| `Invalid cross-device link` in step 1 | `sudo mount --bind "$(realpath "$OLD/datasets")" datasets` (again after every restart) |
| An image of the original benchmark is missing | Build it with `docker compose -f models/<model>/docker-compose.yml build` and write that down. Indirect dependencies may differ, so a difference in `smoke` can come from there. |
| `container …: versions` is a `WARNING` | The image contains another version of a library than `requirements.txt`. If it is older than the reference results (17 April 2026), keep it and write the versions down; `smoke` shows whether the results agree. |
| `data …` is an `ERROR` | The images or splits are not those of the original. Do not edit them. The dataset is left out, the others are run. Details: `brno_state/data_<dataset>.txt`. |
| `data …` is a `WARNING` | The original split does not exist any more, but the test images agree with the original predictions. Not accepted for PCB1. |
| `masks …` is a `WARNING` | Affects only AU-PRO of RD++. Write it down, do not change the masks. |
| `ON HOLD` | Compare the image IDs with `$BACKUP/images.txt` and read `reference_check/comparison_with_reference.json`. If the cause is solved, move the results of this dataset away and start `run`. If the difference is accepted and documented, run the postponed runs with `benchmark/run.py`. |
| `The code changed since preflight`, `… while the queue was running` | `git status`; undo the change. Finished runs belong to the old code. |
| `Running already: benchmark-…` | A container of another command is running. If nobody needs it: `docker kill <name>`. |
| `ScoreMismatchError` in the log | The saved detector gives other scores than the original run. Do not raise the tolerance; report the values. |
| `exclusive` is `null` in a result | A query of nvidia-smi failed. Repeat the run if its latency is to be published. |

A single run by hand: `python benchmark/run.py --dataset bottle --model patchcore --seeds 42`.
To repeat only a profile, move `profile.json` out of the directory of the run.

## D. Optional

**Export of the images** (about 40 GB before compression; they cannot be rebuilt identically):

```bash
docker save $(for m in $MODELS; do echo benchmark-reference/$m; done) | gzip > "$BACKUP/images.tar.gz"
docker run --rm -v anomalydino_dino_hub_cache:/cache:ro anomalydino-anomalydino \
    tar -C /cache -czf - . > "$BACKUP/dino_hub_cache.tar.gz"
```

**AUROC of SimpleNet during the training**, after all its runs. Explains the difference from
published values, which are selected with test data; must not influence any result:

```bash
python tools/simplenet_check.py curve
```

**PCB1:** RD++ reached an AU-PRO of only 0.22–0.25. Open two or three images from `nok/` next
to their masks and write down whether the masks mark the defects.

## E. What can only be verified here

- [ ] The images with the original library versions exist and still run (`preflight`).
- [ ] `simplenet-official` can be built and runs the original code (step 1, phase 2).
- [ ] The containers work without network, with read-only weights, data and splits (`preflight`).
- [ ] The own container is recognised in real `nvidia-smi` output (`preflight`, `smoke`).
- [ ] The local data are those of the original benchmark (`preflight`).
- [ ] PatchCore, AnomalyDINO and RD++ reproduce the reference on the GPU (`smoke`, phases 1, 3).
- [ ] SimpleNet equals the official code on the GPU and on MVTec AD (phase 2).
- [ ] Saved detectors give the same scores on the GPU (`smoke`, every profile).
- [ ] Duration, latency and memory values, and their spread (phase 4).
- [ ] A real foreign process stops a run. Optional test: start a small CUDA program during a
      run; `status` has to show `WAITING`, and the run is repeated afterwards.
