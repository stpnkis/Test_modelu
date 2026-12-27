#!/usr/bin/env python3
"""
Checks that run inside a model container (started by the tools on the host).

    load          load the pretrained network with the code of the method
    environment   library versions, GPU, writable and read-only directories

The last line of the output is ``RESULT`` followed by a JSON object.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import platform
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

RESULT = "RESULT "


def _load_network(model: str) -> Any:
    sys.path.insert(0, "src")
    if model == "patchcore":
        from anomalib.models.image.patchcore.torch_model import PatchcoreModel

        layers = ["layer2", "layer3"]
        return PatchcoreModel(layers=layers, backbone="resnet50", pre_trained=True)
    if model == "rd_plus_plus":
        from train import Encoder

        return Encoder()
    if model == "simplenet":
        from model import SimpleNetConfig, build_backbone

        return build_backbone(SimpleNetConfig())
    from train import DINOv2FeatureExtractor

    return DINOv2FeatureExtractor()


def load(args: argparse.Namespace) -> Dict[str, Any]:
    """Load the network and return a digest of all its tensors."""
    network = _load_network(args.model)
    digest = hashlib.sha256()
    for name, tensor in sorted(network.state_dict().items()):
        digest.update(name.encode())
        digest.update(tensor.cpu().numpy().tobytes())
    count = sum(parameter.numel() for parameter in network.parameters())
    return {"parameters": count, "state_sha256": digest.hexdigest()}


def _write_error(directory: Path, name: str) -> str | None:
    """Try to create a file; return the error message, ``None`` on success."""
    try:
        (directory / name).write_text("probe\n")
    except OSError as error:
        return str(error.strerror)
    return None


def _use_gpu(hold_s: float) -> Dict[str, Any]:
    """Compute a convolution on the GPU and keep its memory for a moment."""
    import torch

    if not torch.cuda.is_available():
        return {"available": False}
    torch.manual_seed(0)
    layer = torch.nn.Conv2d(3, 8, 3)
    images = torch.rand(2, 3, 64, 64)
    expected = layer(images)
    actual = layer.cuda()(images.cuda()).cpu()
    memory = torch.zeros(256, 1024, 1024, device="cuda")  # 1 GiB
    torch.cuda.synchronize()
    time.sleep(hold_s)
    del memory
    return {
        "available": True,
        "name": torch.cuda.get_device_name(0),
        "difference": float((actual - expected).abs().max()),
    }


def environment(args: argparse.Namespace) -> Dict[str, Any]:
    import torch
    import torchvision

    versions = {
        "python": platform.python_version(),
        "torch": torch.__version__.split("+")[0],
        "cuda": torch.version.cuda,
        "torchvision": torchvision.__version__.split("+")[0],
    }
    for package in args.packages:
        try:
            versions[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            versions[package] = None
    directories = {
        **{str(path): "writable" for path in args.writable},
        **{str(path): "read-only" for path in args.read_only},
    }
    return {
        "versions": versions,
        "gpu": _use_gpu(args.hold),
        "directories": [
            {
                "path": path,
                "expected": kind,
                "exists": Path(path).is_dir(),
                "write_error": _write_error(Path(path), args.file_name),
            }
            for path, kind in directories.items()
        ],
    }


def main(argv: List[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[1])
    commands = parser.add_subparsers(dest="command", required=True)
    command = commands.add_parser("load")
    command.add_argument("--model", required=True)
    command.set_defaults(function=load)
    command = commands.add_parser("environment")
    command.add_argument("--packages", nargs="*", default=[])
    command.add_argument("--writable", nargs="*", type=Path, default=[])
    command.add_argument("--read-only", nargs="*", type=Path, default=[])
    command.add_argument("--file-name", default="probe.tmp")
    command.add_argument("--hold", type=float, default=4.0, help="seconds")
    command.set_defaults(function=environment)
    args = parser.parse_args(argv)
    result = args.function(args)
    print(RESULT + json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
