#!/usr/bin/env python3
"""
SimpleNet measurements outside of the benchmark (runs inside the container).

Started by ``tools/simplenet_check.py``. Nothing here writes to ``experiments_v2/``
or influences a benchmark run.

    mvtec  train on the official MVTec AD split, test after every fourth epoch
    time   measure the duration of a training epoch
    curve  repeat a benchmark training and test after every fourth epoch
    smoke  train briefly, save the detector and profile it in a new process
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import tempfile
import time
from dataclasses import asdict, replace
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

import torch
from PIL import Image
from sklearn.metrics import roc_auc_score
from torch.utils.data import ConcatDataset, DataLoader
from torchvision import transforms

REPO_ROOT = Path(__file__).resolve().parent.parent
MODEL_DIR = REPO_ROOT / "models" / "simplenet" / "src"
if not MODEL_DIR.exists():
    MODEL_DIR = REPO_ROOT / "src"  # layout of the container
sys.path[:0] = [str(REPO_ROOT), str(MODEL_DIR)]

from model import SimpleNetConfig, create_model
from train import ImageDirectory, Trainer, make_train_loader

from shared.detector_io import save_detector
from shared.preprocessing import build_transforms, get_image_size
from shared.results_io import PROFILE_FILE
from shared.seed_utils import set_seed
from shared.split_manager import get_split_dir

TEST_INTERVAL = 4  # epochs per meta epoch of the official code
MEAN, STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)


def _synchronize() -> None:
    if torch.cuda.is_available():
        torch.cuda.synchronize()


def image_auroc(model: torch.nn.Module, loader: DataLoader, labels: List[int]) -> float:
    model.eval()
    device = next(model.parameters()).device
    scores: List[float] = []
    for images in loader:
        scores += model.score(images.to(device)).cpu().tolist()
    return float(roc_auc_score(labels, scores))


def train_with_tests(
    train_dir: Path,
    test_dirs: Dict[Path, int],
    transform: Callable,
    image_size: int,
    seed: int,
    config: SimpleNetConfig,
    test_generator: Optional[torch.Generator],
) -> Dict[str, List[float]]:
    """Train like the benchmark and return the test AUROC after every 4 epochs.

    Every loader takes one random number when it is started, by default from the
    global generator. The official code tests during the training in that way, so the
    noise of both is equal only without ``test_generator``. With a generator of its
    own, testing does not influence the training.
    """
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    set_seed(seed)
    loader = make_train_loader(train_dir, transform, config)
    datasets = [ImageDirectory(path, transform) for path in test_dirs]
    labels: List[int] = []
    for dataset, label in zip(datasets, test_dirs.values()):
        labels += [label] * len(dataset)
    test_loader = DataLoader(
        ConcatDataset(datasets),
        batch_size=config.batch_size,
        num_workers=config.num_workers,
        generator=test_generator,
    )
    model = create_model(config, image_size, device)
    trainer = Trainer(model, config)
    result: Dict[str, List[float]] = {"epoch": [], "auroc": [], "loss": []}
    for epoch in range(1, config.epochs + 1):
        values = trainer.train_epoch(loader)
        if epoch % TEST_INTERVAL == 0:
            auroc = image_auroc(model, test_loader, labels)
            result["epoch"].append(epoch)
            result["auroc"].append(auroc)
            result["loss"].append(values["loss"])
            print(f"epoch {epoch}: loss {values['loss']:.5f}, AUROC {auroc:.4f}")
    return result


def run_mvtec(args: argparse.Namespace, config: SimpleNetConfig) -> Dict[str, Any]:
    root = args.data / args.category
    transform = transforms.Compose(
        [
            transforms.Resize(args.resize),
            transforms.CenterCrop(args.image_size),
            transforms.ToTensor(),
            transforms.Normalize(MEAN, STD),
        ]
    )
    test_dirs = {
        path: int(path.name != "good") for path in sorted((root / "test").iterdir())
    }
    curve = train_with_tests(
        root / "train" / "good",
        test_dirs,
        transform,
        args.image_size,
        args.seed,
        config,
        test_generator=None,
    )
    names = ("category", "seed", "resize", "image_size")
    return {**{name: getattr(args, name) for name in names}, **curve}


def _split_dir(args: argparse.Namespace) -> Path:
    return get_split_dir(args.splits_root, args.dataset_id, args.seed, args.n_train)


def _train_timed(
    args: argparse.Namespace, config: SimpleNetConfig
) -> tuple[torch.nn.Module, List[float]]:
    """Train all epochs of ``config`` and return the model and their durations."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    set_seed(args.seed)
    transform = build_transforms(args.preprocessing_mode)
    size = get_image_size(args.preprocessing_mode)
    loader = make_train_loader(_split_dir(args) / "train" / "ok", transform, config)
    model = create_model(config, size, device)
    trainer = Trainer(model, config)
    seconds = []
    for _ in range(config.epochs):
        start = time.perf_counter()
        trainer.train_epoch(loader)
        _synchronize()
        seconds.append(time.perf_counter() - start)
    return model, seconds


def run_time(args: argparse.Namespace, config: SimpleNetConfig) -> Dict[str, Any]:
    """Measure two epochs; only the first one contains the start of CUDA."""
    _, seconds = _train_timed(args, replace(config, epochs=2))
    return {
        "dataset_id": args.dataset_id,
        "n_train": args.n_train,
        "first_epoch_s": seconds[0],
        "epoch_s": seconds[1],
        "epochs": config.epochs,
    }


def run_smoke(args: argparse.Namespace, config: SimpleNetConfig) -> Dict[str, Any]:
    """Check training, saving and loading. The result has no scientific meaning."""
    model, seconds = _train_timed(args, config)
    model.eval()
    device = next(model.parameters()).device
    transform = build_transforms(args.preprocessing_mode)
    images = [
        path
        for part in ("ok", "nok")
        for path in sorted((_split_dir(args) / "test" / part).iterdir())[:4]
    ]
    dataset = [transform(Image.open(path).convert("RGB")) for path in images]
    scores = [model.score(x.unsqueeze(0).to(device)).cpu().tolist()[0] for x in dataset]
    with tempfile.TemporaryDirectory() as directory:
        weights = save_detector(
            directory,
            args.dataset_id,
            "simplenet",
            args.seed,
            config=asdict(config),
            state=model.state_dict(),
            image_paths=[path.as_posix() for path in images],
            scores=scores,
            batch_size=1,
            n_train=args.n_train,
        )
        command = [sys.executable, "-m", "shared.profile_detector"]
        command += ["--run-dir", str(weights.parent), "--source-dir", str(MODEL_DIR)]
        subprocess.run([*command, "--iterations", "20"], check=True)
        profile = json.loads(weights.with_name(PROFILE_FILE).read_text())
    return {
        "note": "Smoke test with few epochs, not a benchmark result.",
        "dataset_id": args.dataset_id,
        "n_train": args.n_train,
        "epochs": config.epochs,
        "epoch_s": seconds[-1],
        "device": str(device),
        "score_check": profile["score_check"],
        "memory": profile["memory"],
    }


def run_curve(args: argparse.Namespace, config: SimpleNetConfig) -> Dict[str, Any]:
    split_dir = _split_dir(args)
    curve = train_with_tests(
        split_dir / "train" / "ok",
        {split_dir / "test" / "ok": 0, split_dir / "test" / "nok": 1},
        build_transforms(args.preprocessing_mode),
        get_image_size(args.preprocessing_mode),
        args.seed,
        config,
        test_generator=torch.Generator().manual_seed(0),
    )
    return {
        "note": "Explains differences from published values. Uses test data after "
        "every fourth epoch, so it must not influence any result or selection.",
        "dataset_id": args.dataset_id,
        "n_train": args.n_train,
        "seed": args.seed,
        **curve,
    }


def main(argv: List[str] | None = None, config: SimpleNetConfig | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[1])
    commands = parser.add_subparsers(dest="command", required=True)
    mvtec = commands.add_parser("mvtec")
    mvtec.add_argument("--data", type=Path, required=True)
    mvtec.add_argument("--category", required=True)
    mvtec.add_argument("--seed", type=int, required=True)
    mvtec.add_argument("--resize", type=int, required=True)
    mvtec.add_argument("--image-size", type=int, required=True)
    for name in ("time", "curve", "smoke"):
        command = commands.add_parser(name)
        command.add_argument("--dataset-id", required=True)
        command.add_argument("--n-train", type=int, required=True)
        command.add_argument("--seed", type=int, required=True)
        command.add_argument("--splits-root", required=True)
        command.add_argument("--preprocessing-mode", default="baseline")
    for command in commands.choices.values():
        command.add_argument("--output", type=Path, required=True)
        # The benchmark always uses the full number; fewer epochs are for tests.
        command.add_argument("--epochs", type=int, default=SimpleNetConfig().epochs)
    args = parser.parse_args(argv)

    config = replace(config or SimpleNetConfig(), epochs=args.epochs)
    functions = {"mvtec": run_mvtec, "time": run_time}
    functions |= {"curve": run_curve, "smoke": run_smoke}
    run = functions[args.command]
    result = {**run(args, config), "config": asdict(config)}
    result["torch_version"] = torch.__version__
    if torch.cuda.is_available():
        result["gpu_name"] = torch.cuda.get_device_name(0)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(f"Saved: {args.output}")


if __name__ == "__main__":
    main()
