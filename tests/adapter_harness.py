"""
Run a model adapter on the CPU without training and without downloads.

Used by ``test_adapters.py`` in separate processes, because all models use the
same module names. Pretrained weights are replaced by random ones and training by
a function that only stores an untrained model, so the scores are meaningless;
the point is that scoring, thresholding, saving and loading are the real code.

    python tests/adapter_harness.py run     <model> <code root> <splits> <output>
    python tests/adapter_harness.py profile <model> <code root> <splits> <output>
"""

from __future__ import annotations

import importlib
import sys
from pathlib import Path

import torch

SEED = 42
N_TRAIN = 3
TINY = {
    "dataset_id": "tiny",
    "split_policy": "custom_holdout",
    "official_train_ok": 0,
    "official_test_ok": 0,
    "total_nok": 3,
    "val_ok_count": 2,
    "main_train_ok": N_TRAIN,
    "custom_test_ok_count": 3,
    "few_shot_levels": [N_TRAIN],
}


def register_dataset() -> None:
    from shared.dataset_registry import DATASET_CONFIGS, DatasetConfig

    DATASET_CONFIGS["tiny"] = DatasetConfig(**TINY)


class FakeDino(torch.nn.Module):
    """Stand-in for DINOv2 ViT-S/14 with the interface used by the adapter."""

    def __init__(self) -> None:
        super().__init__()
        self.patches = torch.nn.Conv2d(3, 384, 14, stride=14)
        self.blocks = torch.nn.ModuleList(torch.nn.Linear(384, 384) for _ in range(12))

    def get_intermediate_layers(self, x, n, norm):
        tokens = self.patches(x).flatten(2).transpose(1, 2)
        return tuple(self.blocks[i](tokens) for i in n)


def _run_dir(output: Path, model: str) -> Path:
    mode = output / "tiny" / model / "mode=baseline"
    return mode / f"n_train={N_TRAIN}" / f"seed={SEED}"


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
    """Replace training by storing an untrained model."""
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
    elif model == "simplenet":
        train = importlib.import_module("train")

        def store_simplenet(output_dir, image_size, backbone, **kwargs):
            torch.manual_seed(1)
            path = Path(output_dir) / "model_best.pth"
            path.parent.mkdir(parents=True, exist_ok=True)
            config = {
                "backbone": backbone,
                "layers": ["layer2", "layer3"],
                "adaptor_dim": 1536,
                "in_features": 1536,
                "image_size": image_size,
            }
            torch.save(
                {
                    "adaptor_state_dict": train.Adaptor(1536, 1536).state_dict(),
                    "discriminator_state_dict": train.Discriminator(1536).state_dict(),
                    "config": config,
                },
                path,
            )
            return str(path)

        adapter.train_simplenet = store_simplenet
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


def shorten_profiling(adapter) -> None:
    """Call the profiled functions once instead of 81 times."""
    from shared.runtime_profiler import RuntimeResult

    def call_once(model_only_fn, end_to_end_fn, **kwargs):
        model_only_fn()
        end_to_end_fn()
        return RuntimeResult()

    adapter.profile_model = call_once


def run(model: str, splits: Path, output: Path) -> None:
    stub_backbones(weights_seed=7)
    adapter = importlib.import_module("run_benchmark")
    stub_training(model, adapter)
    shorten_profiling(adapter)
    sys.argv = ["run_benchmark.py", "--dataset-id", "tiny", "--seed", str(SEED)]
    sys.argv += ["--n-train", str(N_TRAIN), "--splits-root", str(splits)]
    sys.argv += ["--experiments-root", str(output)]
    adapter.main()


def profile(model: str, splits: Path, output: Path) -> None:
    # Other random weights than in run(): the scores can only match if every
    # tensor comes from the saved file.
    stub_backbones(weights_seed=8)
    detector = importlib.import_module("detector")
    profile_detector = importlib.import_module("shared.profile_detector")
    profile_detector.profile_run(
        _run_dir(output, model),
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
    register_dataset()
    {"run": run, "profile": profile}[action](model, Path(splits), Path(output))


if __name__ == "__main__":
    main()
