"""
Run a model adapter on the CPU without training and without downloads.

Used by ``test_adapters.py`` and ``test_simplenet_benchmark.py`` in separate
processes, because all models use the same module names. Pretrained weights are
replaced by random ones and training by a function that only stores an untrained
model, so the scores are meaningless; the point is that scoring, thresholding,
saving and loading are the real code. SimpleNet is really trained, for two epochs.

    python tests/adapter_harness.py run     <model> <code root> <splits> <output>
    python tests/adapter_harness.py profile <model> <code root> <splits> <output>
"""

from __future__ import annotations

import importlib
import json
import os
import subprocess
import sys
from dataclasses import replace
from pathlib import Path

import torch

SEED = 42
VAL_OK, TEST_OK, TEST_NOK = 2, 3, 3
FINGERPRINT = {"run_sha256": "0" * 64}
PROVENANCE = {"git_sha": "a" * 40, "git_dirty": False, "fingerprint": FINGERPRINT}


def n_train(model: str) -> int:
    """Return the training size; ten images give SimpleNet batches of 8 and 2."""
    return 10 if model == "simplenet" else 3


def register_dataset(model: str) -> None:
    from shared.dataset_registry import DATASET_CONFIGS, DatasetConfig

    DATASET_CONFIGS["tiny"] = DatasetConfig(
        dataset_id="tiny",
        split_policy="custom_holdout",
        official_train_ok=0,
        official_test_ok=0,
        total_nok=TEST_NOK,
        val_ok_count=VAL_OK,
        main_train_ok=n_train(model),
        custom_test_ok_count=TEST_OK,
        few_shot_levels=[n_train(model)],
    )


def create_tiny_split(model: str, work: Path) -> None:
    """Create a data set of random images and its split in ``work``."""
    import numpy as np
    from PIL import Image

    from shared.dataset_registry import DATASET_CONFIGS
    from shared.split_manager import create_split

    rng = np.random.default_rng(0)
    dataset = work / "datasets" / "tiny"
    n_ok = n_train(model) + VAL_OK + TEST_OK
    for name, count in (("ok", n_ok), ("nok", TEST_NOK)):
        (dataset / name).mkdir(parents=True)
        for i in range(count):
            pixels = rng.integers(0, 256, (70, 90, 3), dtype=np.uint8)
            Image.fromarray(pixels).save(dataset / name / f"{name}_{i}.png")
    register_dataset(model)
    try:
        create_split(dataset, work / "splits", "tiny", n_train(model), SEED)
    finally:
        del DATASET_CONFIGS["tiny"]


def start(
    action: str, model: str, root: Path, work: Path, output: str
) -> subprocess.Popen:
    """Start this file in a new process, without GPU and with a fake provenance."""
    env = {
        **os.environ,
        "BENCHMARK_PROVENANCE": json.dumps(PROVENANCE),
        "CUDA_VISIBLE_DEVICES": "",
        "PYTHONDONTWRITEBYTECODE": "1",
    }
    return subprocess.Popen(
        [sys.executable, __file__, action, model, str(root), "splits", output],
        cwd=work,
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )


def finish(process: subprocess.Popen) -> str:
    """Wait for a process and return its output."""
    output = process.communicate()[0]
    assert process.returncode == 0, output[-5000:]
    return output


class FakeDino(torch.nn.Module):
    """Stand-in for DINOv2 ViT-S/14 with the interface used by the adapter."""

    def __init__(self) -> None:
        super().__init__()
        self.patches = torch.nn.Conv2d(3, 384, 14, stride=14)
        self.blocks = torch.nn.ModuleList(torch.nn.Linear(384, 384) for _ in range(12))

    def get_intermediate_layers(self, x, n, norm):
        tokens = self.patches(x).flatten(2).transpose(1, 2)
        return tuple(self.blocks[i](tokens) for i in n)


def run_dir(output: Path, model: str) -> Path:
    mode = output / "tiny" / model / "mode=baseline"
    return mode / f"n_train={n_train(model)}" / f"seed={SEED}"


def stub_backbones(weights_seed: int) -> None:
    """Replace pretrained backbones by randomly initialised ones."""
    import torchvision

    build = torchvision.models.wide_resnet50_2

    def random_wide_resnet(weights=None):
        torch.manual_seed(weights_seed)
        return build(weights=None)

    def random_dino(*args, **kwargs):
        torch.manual_seed(weights_seed)
        return FakeDino()

    torchvision.models.wide_resnet50_2 = random_wide_resnet
    torch.hub.load = random_dino


def stub_training(model: str, adapter) -> None:
    """Replace training by storing an untrained model, or shorten it."""
    if model == "rd_plus_plus":
        train = importlib.import_module("train")

        def store_rd(output_dir, image_size, **kwargs):
            torch.manual_seed(1)
            path = Path(output_dir) / "model_best.pth"
            path.parent.mkdir(parents=True, exist_ok=True)
            train._save_checkpoint(
                path,
                train.Decoder(layers=(3, 4, 6), width_per_group=128),
                train.BottleneckNetwork(width_per_group=128),
                train.MultiProjectionLayer(base=64),
                image_size,
            )
            return str(path)

        adapter.train_rd_plus_plus = store_rd
    elif model == "patchcore":
        import timm

        create_model = timm.create_model

        def random_timm(*args, **kwargs):
            torch.manual_seed(7)
            return create_model(*args, **{**kwargs, "pretrained": False})

        class StoreMemoryBank:
            def __init__(self, **kwargs):
                pass

            def fit(self, model, datamodule):
                torch.manual_seed(1)
                model.model.memory_bank = torch.rand(300, 1536)

        timm.create_model = random_timm
        adapter.Engine = StoreMemoryBank
    elif model == "simplenet":
        adapter.CONFIG = replace(adapter.CONFIG, epochs=2)


def shorten_profiling(adapter) -> None:
    """Call the profiled functions once instead of 81 times."""
    from shared.runtime_profiler import RuntimeResult

    def call_once(model_only_fn, end_to_end_fn, fit_time_s, **kwargs):
        model_only_fn()
        end_to_end_fn()
        return RuntimeResult(fit_time_s=fit_time_s)

    adapter.profile_model = call_once


def run(model: str, splits: Path, output: Path) -> None:
    stub_backbones(weights_seed=7)
    adapter = importlib.import_module("run_benchmark")
    stub_training(model, adapter)
    shorten_profiling(adapter)
    sys.argv = ["run_benchmark.py", "--dataset-id", "tiny", "--seed", str(SEED)]
    sys.argv += ["--n-train", str(n_train(model)), "--splits-root", str(splits)]
    sys.argv += ["--experiments-root", str(output)]
    adapter.main()


def profile(model: str, splits: Path, output: Path) -> None:
    # Other random weights than in run(): the scores can only match if every
    # tensor comes from the saved file.
    stub_backbones(weights_seed=8)
    detector = importlib.import_module("detector")
    profile_detector = importlib.import_module("shared.profile_detector")
    profile_detector.profile_run(
        run_dir(output, model),
        detector.load,
        torch.device("cpu"),
        warmup=1,
        iterations=3,
    )


def main() -> None:
    action, model, root, splits, output = sys.argv[1:]
    root = Path(root).resolve()
    source = root / "models" / model / "src"
    sys.path[:0] = [str(source), str(root)]
    register_dataset(model)
    {"run": run, "profile": profile}[action](model, Path(splits), Path(output))


if __name__ == "__main__":
    main()
