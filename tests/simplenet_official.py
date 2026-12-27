"""
Load the original SimpleNet code and the implementation of the benchmark.

The original files in ``third_party/simplenet_official/`` are executed as they are.
Only libraries for logging and plots are replaced by stand-ins while the modules are
imported, so the tests need no additional packages.
"""

from __future__ import annotations

import importlib
import importlib.util
import re
import sys
import types
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict, Iterator, List

import torch
import torchvision  # noqa: F401  (imported before the stand-ins are active)

REPO_ROOT = Path(__file__).resolve().parent.parent
OFFICIAL_DIR = REPO_ROOT / "third_party" / "simplenet_official"
CURRENT_DIR = REPO_ROOT / "models" / "simplenet" / "src"
MEAN, STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)


class _Silent:
    """Progress bar or plot object that does nothing."""

    def __init__(self, iterable: Any = None, **kwargs: Any) -> None:
        self.iterable = iterable

    def __enter__(self) -> _Silent:
        return self

    def __exit__(self, *args: Any) -> None:
        pass

    def __iter__(self) -> Iterator[Any]:
        return iter(self.iterable)

    def set_description_str(self, text: str) -> None:
        pass

    def update(self, n: int) -> None:
        pass


class ScalarRecorder:
    """Stand-in for the TensorBoard writer that keeps all values."""

    def __init__(self, log_dir: str) -> None:
        self.values: Dict[str, List[float]] = {}

    def add_scalar(self, name: str, value: Any, step: int) -> None:
        self.values.setdefault(name, []).append(float(value))


def _stand_ins() -> Dict[str, types.ModuleType]:
    contents = {
        "torch.utils.tensorboard": {"SummaryWriter": ScalarRecorder},
        "tqdm": {"tqdm": _Silent},
        "cv2": {},
        "pandas": {},
        "skimage": {"measure": None},
        "matplotlib": {"pyplot": None},
        "matplotlib.pyplot": {},
    }
    modules = {}
    for name, attributes in contents.items():
        modules[name] = types.ModuleType(name)
        vars(modules[name]).update(attributes)
    return modules


@contextmanager
def _import_from(
    directory: Path, stand_ins: Dict[str, types.ModuleType]
) -> Iterator[None]:
    """Import from a directory without leaving modules or paths behind.

    Several models use the same module names, e.g. ``train``.
    """
    before, path = dict(sys.modules), list(sys.path)
    sys.modules.update(stand_ins)
    sys.path[:0] = [str(directory), str(REPO_ROOT)]
    try:
        yield
    finally:
        sys.path[:] = path
        for name, module in list(sys.modules.items()):
            file = getattr(module, "__file__", None) or ""
            if name in stand_ins or file.startswith(str(directory)):
                del sys.modules[name]
        for name in stand_ins:
            if name in before:
                sys.modules[name] = before[name]


def load_official() -> SimpleNamespace:
    with _import_from(OFFICIAL_DIR, _stand_ins()):
        return SimpleNamespace(
            simplenet=importlib.import_module("simplenet"),
            utils=importlib.import_module("utils"),
            mvtec=importlib.import_module("datasets.mvtec"),
        )


def load_current() -> SimpleNamespace:
    with _import_from(CURRENT_DIR, {}):
        return SimpleNamespace(
            model=importlib.import_module("model"),
            train=importlib.import_module("train"),
        )


def load_container_tool() -> types.ModuleType:
    """Load ``tools/simplenet_container.py`` with the modules of the implementation."""
    path = REPO_ROOT / "tools" / "simplenet_container.py"
    with _import_from(CURRENT_DIR, {}):
        spec = importlib.util.spec_from_file_location("simplenet_container", path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module


def run_sh_options() -> Dict[str, Any]:
    """Return the options of the ``net`` and ``dataset`` commands in ``run.sh``."""
    text = (OFFICIAL_DIR / "run.sh").read_text().replace("\\\n", " ")
    command = text[text.index("python3 main.py") :]
    options: Dict[str, Any] = {}
    for name, value in re.findall(r"\s--?([a-z_]+) ([\w.]+)", command):
        number = float(value) if re.fullmatch(r"[\d.]+", value) else None
        if number is None:
            options.setdefault(name, []).append(value)
        else:
            options[name] = int(number) if number.is_integer() else number
    return options


def official_model(
    official: SimpleNamespace,
    backbone: torch.nn.Module,
    image_size: int,
    device: torch.device,
    log_dir: Path,
) -> Any:
    """Build the original model as ``main.py`` does with the options of ``run.sh``."""
    options = run_sh_options()
    names = (
        "pretrain_embed_dimension",
        "target_embed_dimension",
        "patchsize",
        "meta_epochs",
        "embedding_size",
        "gan_epochs",
        "noise_std",
        "dsc_hidden",
        "dsc_layers",
        "dsc_margin",
        "pre_proj",
    )
    net = official.simplenet.SimpleNet(device)
    net.load(
        backbone=backbone,
        layers_to_extract_from=options["le"],
        device=device,
        input_shape=(3, image_size, image_size),
        **{name: options[name] for name in names},
    )
    net.set_model_dir(str(log_dir), "test")
    return net
