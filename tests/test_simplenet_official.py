"""
Compare SimpleNet of the benchmark with the original code, number by number.

The expected values come from the unmodified files in ``third_party/``. The backbone
has random weights, so nothing is downloaded. Every test prints the measured
difference; show them with ``pytest -s``.

    SIMPLENET_TEST_DEVICE=cuda python -m pytest -s tests/test_simplenet_official.py
"""

from __future__ import annotations

import copy
import hashlib
import json
import os
from dataclasses import replace

import numpy as np
import pytest
import torch
import torchvision
from PIL import Image
from torchvision import transforms

from tests.simplenet_official import (
    MEAN,
    OFFICIAL_DIR,
    STD,
    load_current,
    load_official,
    official_model,
    run_sh_options,
)

DEVICE = torch.device(os.environ.get("SIMPLENET_TEST_DEVICE", "cpu"))
SIZE = 64  # 8 x 8 patches; the feature test also uses the real sizes
FEATURE_TOLERANCE = 1e-5  # absolute
TRAINING_TOLERANCE = 1e-4  # relative


def _report(name: str, value: float, limit: float) -> None:
    print(f"\n[measured] {name}: {value:.3g} (limit {limit:g})", end="")


def _relative(actual: torch.Tensor, expected: torch.Tensor) -> float:
    """Return the largest relative difference of single values."""
    actual, expected = actual.detach().cpu().double(), expected.detach().cpu().double()
    # NaN propagates and fails every comparison with a tolerance.
    return float(((actual - expected).abs() / expected.abs().clamp(min=1e-12)).max())


@pytest.fixture(autouse=True)
def deterministic_convolutions(monkeypatch):
    """Both implementations use this setting in real runs; it matters on a GPU."""
    monkeypatch.setattr(torch.backends.cudnn, "deterministic", True)


@pytest.fixture(scope="module")
def official():
    return load_official()


@pytest.fixture(scope="module")
def current():
    return load_current()


@pytest.fixture(scope="module")
def config(current):
    return current.model.SimpleNetConfig()


@pytest.fixture(scope="module")
def backbone():
    """Randomly initialised backbone in the state torchvision returns it."""
    torch.manual_seed(7)
    return torchvision.models.wide_resnet50_2(weights=None)


@pytest.fixture
def pair(official, current, config, backbone, tmp_path):
    """Return a function that builds both models with equal weights."""

    def build(size=SIZE):
        theirs = official_model(
            official, copy.deepcopy(backbone).to(DEVICE), size, DEVICE, tmp_path
        )
        own_backbone = copy.deepcopy(backbone).to(DEVICE)
        current.model.pass_dummy_image(own_backbone, size)
        ours = current.model.SimpleNet(own_backbone, config).to(DEVICE)
        for own, original in _parts(ours, theirs):
            assert [v.shape for v in own.state_dict().values()] == [
                v.shape for v in original.state_dict().values()
            ]
            values = original.state_dict().values()
            own.load_state_dict(dict(zip(own.state_dict(), values)))
        return ours, theirs

    return build


def _parts(ours, theirs):
    return (
        (ours.adaptor, theirs.pre_projection),
        (ours.discriminator, theirs.discriminator),
    )


def _images(count, size=SIZE, seed=0):
    generator = torch.Generator().manual_seed(seed)
    return torch.randn(count, 3, size, size, generator=generator)


# ── Origin and configuration ─────────────────────────────────────────────────


def test_official_files_are_unmodified(current):
    """The files have the Git object IDs of the recorded commit."""
    source = json.loads((OFFICIAL_DIR / "SOURCE.json").read_text())
    assert source["commit"] == current.model.OFFICIAL_COMMIT
    stored = {
        path.relative_to(OFFICIAL_DIR).as_posix()
        for path in OFFICIAL_DIR.rglob("*")
        if path.is_file() and "__pycache__" not in path.parts
    }
    assert stored == {*source["files"], "SOURCE.json"}
    for name, expected in source["files"].items():
        content = (OFFICIAL_DIR / name).read_bytes()
        blob = b"blob %d\0" % len(content) + content
        assert hashlib.sha1(blob).hexdigest() == expected, name


def test_configuration_equals_run_sh(config):
    options = run_sh_options()
    assert options["b"] == ["wideresnet50"]
    assert list(config.layers) == options["le"]
    assert config.patch_size == options["patchsize"]
    assert config.layer_dim == options["pretrain_embed_dimension"]
    assert config.feature_dim == options["target_embed_dimension"]
    assert config.discriminator_hidden == options["dsc_hidden"]
    assert config.noise_std == options["noise_std"]
    assert config.margin == options["dsc_margin"]
    assert config.batch_size == options["batch_size"]
    assert config.epochs == options["meta_epochs"] * options["gan_epochs"] == 160
    assert (options["pre_proj"], options["dsc_layers"]) == (1, 2)


def test_optimizers_equal_the_official_ones(pair, current, config):
    ours, theirs = pair()
    trainer = current.train.Trainer(ours, config)
    for own, original in zip(trainer.optimizers, (theirs.proj_opt, theirs.dsc_opt)):
        assert type(own) is type(original)
        assert own.defaults == original.defaults
    assert not theirs.cos_lr  # no learning rate schedule


# ── Networks ─────────────────────────────────────────────────────────────────


@pytest.mark.parametrize("size", [224, 288])
def test_features(pair, size):
    ours, theirs = pair(size)
    images = _images(2, size).to(DEVICE)
    expected, shapes = theirs._embed(images)
    actual = ours.extractor(images)
    assert actual.shape == expected.shape == (2 * (size // 8) ** 2, 1536)
    assert shapes[0] == [size // 8, size // 8]
    difference = float((actual - expected).abs().max())
    _report(f"features {size} px, absolute", difference, FEATURE_TOLERANCE)
    assert difference <= FEATURE_TOLERANCE
    assert expected.abs().max() > 0.1


def test_dummy_image_changes_the_batchnorm_statistics(pair, backbone):
    """The official set-up is not neutral; without this step the features differ."""
    ours, theirs = pair()
    expected = theirs.backbone.state_dict()
    for own, name in ((ours.extractor.stem[1], "bn1"), (ours.extractor.layer3, None)):
        prefix = name or "layer3"
        for key, value in own.state_dict().items():
            assert torch.equal(value, expected[f"{prefix}.{key}"]), key
    assert not torch.equal(
        ours.extractor.stem[1].running_mean.cpu(), backbone.bn1.running_mean
    )


@pytest.mark.parametrize("training", [True, False])
def test_adaptor_and_discriminator(pair, training):
    ours, theirs = pair()
    generator = torch.Generator().manual_seed(3)
    features = torch.randn(64, 1536, generator=generator).to(DEVICE)
    for own, original in _parts(ours, theirs):
        own.train(training)
        original.train(training)
        with torch.no_grad():
            expected, actual = original(features), own(features)
        difference = float((actual - expected).abs().max())
        mode = "train" if training else "eval"
        _report(f"{type(own).__name__} ({mode}), absolute", difference, 1e-6)
        assert difference <= 1e-6
        features = expected
    # BatchNorm statistics after the training mode
    for own, original in _parts(ours, theirs):
        for a, b in zip(own.state_dict().values(), original.state_dict().values()):
            assert torch.equal(a, b)


def test_extractor_is_always_in_evaluation_mode(pair):
    ours, _ = pair()
    ours.train()
    assert ours.adaptor.training and ours.discriminator.training
    assert not any(module.training for module in ours.extractor.modules())
    assert not any(p.requires_grad for p in ours.extractor.parameters())


# ── Training ─────────────────────────────────────────────────────────────────


def _train_both(pair, current, config):
    """Four epochs of three batches (8, 8 and 3 images) with equal noise."""
    ours, theirs = pair()
    start = [copy.deepcopy(own.state_dict()) for own, _ in _parts(ours, theirs)]
    batches = list(_images(19).split(8))
    torch.manual_seed(11)
    theirs._train_discriminator([{"image": batch} for batch in batches])
    recorded = theirs.logger.logger.values
    trainer = current.train.Trainer(ours, config)
    ours.train()
    torch.manual_seed(11)
    steps = [trainer.step(batch) for _ in range(4) for batch in batches]
    return ours, theirs, start, steps, recorded


def test_training_steps(pair, current, config):
    ours, theirs, start, steps, recorded = _train_both(pair, current, config)
    assert len(steps) == len(recorded["loss"]) == 12
    for name in ("loss", "p_true", "p_fake"):
        actual = torch.tensor([step[name] for step in steps])
        difference = _relative(actual, torch.tensor(recorded[name]))
        _report(f"12 steps, {name}, relative", difference, TRAINING_TOLERANCE)
        assert difference <= TRAINING_TOLERANCE
    largest, moved = 0.0, []
    for (own, original), initial in zip(_parts(ours, theirs), start):
        for (key, a), b in zip(
            own.state_dict().items(), original.state_dict().values()
        ):
            largest = max(largest, _relative(a, b))
            if key.endswith("weight"):
                moved.append(float((a - initial[key]).norm() / initial[key].norm()))
    _report("12 steps, all weights, relative", largest, TRAINING_TOLERANCE)
    assert largest <= TRAINING_TOLERANCE
    # The training has to change the weights by much more than the tolerance.
    print(f"\n[measured] smallest relative change by the training: {min(moved):.2g}")
    assert min(moved) > 5 * TRAINING_TOLERANCE


def test_same_seed_gives_the_same_training(
    official, current, config, monkeypatch, tmp_path
):
    """From the seed to the trained weights: initialisation, order of the images,
    preprocessing, noise and updates, with the data set class of the original."""
    rng = np.random.default_rng(0)
    directory = tmp_path / "screw" / "train" / "good"
    directory.mkdir(parents=True)
    for i in range(11):
        pixels = rng.integers(0, 256, (120, 150, 3), dtype=np.uint8)
        Image.fromarray(pixels).save(directory / f"{i:03d}.png")
    create = torchvision.models.wide_resnet50_2
    random_backbone = lambda weights=None: create(weights=None)  # noqa: E731
    monkeypatch.setattr(torchvision.models, "wide_resnet50_2", random_backbone)

    dataset = official.mvtec.MVTecDataset(
        str(tmp_path), "screw", resize=80, imagesize=SIZE
    )
    loader = torch.utils.data.DataLoader(
        dataset, batch_size=8, shuffle=True, num_workers=2, prefetch_factor=2
    )
    official.utils.fix_seeds(5, DEVICE)
    theirs = official_model(official, create().to(DEVICE), SIZE, DEVICE, tmp_path)
    theirs._train_discriminator(loader)

    transform = transforms.Compose(
        [
            transforms.Resize(80),
            transforms.CenterCrop(SIZE),
            transforms.ToTensor(),
            transforms.Normalize(MEAN, STD),
        ]
    )
    official.utils.fix_seeds(5, DEVICE)
    ours, log = current.train.train_simplenet(
        directory, transform, SIZE, replace(config, epochs=4), DEVICE
    )
    largest = max(
        _relative(a, b)
        for own, original in _parts(ours, theirs)
        for a, b in zip(own.state_dict().values(), original.state_dict().values())
    )
    _report("training from the same seed, relative", largest, TRAINING_TOLERANCE)
    assert largest <= TRAINING_TOLERANCE
    losses = np.reshape(theirs.logger.logger.values["loss"], (4, 2)).mean(axis=1)
    assert [row["loss"] for row in log] == pytest.approx(losses, rel=TRAINING_TOLERANCE)


def test_only_training_images_are_read(current, config, monkeypatch, tmp_path):
    for part in ("train/ok", "val/ok", "test/ok", "test/nok"):
        (tmp_path / part).mkdir(parents=True)
        Image.new("RGB", (SIZE, SIZE), "gray").save(tmp_path / part / "a.png")
    opened = []
    open_image = Image.open
    monkeypatch.setattr(
        current.train.Image, "open", lambda p: opened.append(p) or open_image(p)
    )
    create = torchvision.models.wide_resnet50_2
    monkeypatch.setattr(
        torchvision.models, "wide_resnet50_2", lambda weights: create(weights=None)
    )
    current.train.train_simplenet(
        tmp_path / "train" / "ok",
        transforms.ToTensor(),
        SIZE,
        replace(config, epochs=2, num_workers=0),
        DEVICE,
    )
    assert opened == [tmp_path / "train" / "ok" / "a.png"] * 2


def test_the_last_epoch_is_kept(current, config, monkeypatch, tmp_path):
    """Neither the best loss nor any other criterion selects the model."""
    Image.new("RGB", (SIZE, SIZE), "gray").save(tmp_path / "a.png")
    create = torchvision.models.wide_resnet50_2
    monkeypatch.setattr(
        torchvision.models, "wide_resnet50_2", lambda weights: create(weights=None)
    )
    states, losses = [], [0.1, 0.5, 0.9]
    train_epoch = current.train.Trainer.train_epoch

    def recorded_epoch(self, loader):
        values = train_epoch(self, loader)
        states.append(copy.deepcopy(self.model.state_dict()))
        return {**values, "loss": losses[len(states) - 1]}

    monkeypatch.setattr(current.train.Trainer, "train_epoch", recorded_epoch)
    small = replace(config, epochs=3, num_workers=0)
    model, log = current.train.train_simplenet(
        tmp_path, transforms.ToTensor(), SIZE, small, DEVICE
    )
    assert [row["loss"] for row in log] == losses  # the first epoch is the best
    final = model.state_dict()
    assert all(torch.equal(final[key], states[-1][key]) for key in final)
    assert not torch.equal(final["adaptor.weight"], states[0]["adaptor.weight"])
    assert not model.training


# ── Scores ───────────────────────────────────────────────────────────────────


def test_scores(pair, current, config):
    ours, theirs, *_ = _train_both(pair, current, config)
    images = _images(5, seed=1)
    expected, _, _ = theirs._predict(images)
    actual = ours.eval().score(images.to(DEVICE)).cpu().numpy()
    difference = float(np.abs(actual - np.array(expected)).max())
    _report("image scores, absolute", difference, FEATURE_TOLERANCE)
    assert actual.shape == (5,)
    assert difference <= FEATURE_TOLERANCE
    assert np.ptp(expected) > 100 * FEATURE_TOLERANCE


def test_higher_scores_mean_more_anomalous(pair, current, config):
    """Noisy features, the anomalies of the training, get higher scores."""
    ours, _ = pair()
    images = _images(4).to(DEVICE)
    strong = replace(config, noise_std=1.0)  # separable after a few steps
    trainer = current.train.Trainer(ours, strong)
    ours.train()
    torch.manual_seed(0)
    for _ in range(30):
        trainer.step(images)
    ours.eval()
    normal_scores = ours.score(images)
    ours.adaptor.register_forward_hook(
        lambda module, inputs, output: output + trainer._noise(output.shape)
    )
    noisy_scores = ours.score(images)
    print(
        f"\n[measured] normal {normal_scores.max():.2f}, noisy {noisy_scores.min():.2f}"
    )
    assert normal_scores.max() < noisy_scores.min()
