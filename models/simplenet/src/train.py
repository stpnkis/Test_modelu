"""
Training of SimpleNet (``SimpleNet._train_discriminator`` of the official code).

The official code evaluates the test set after every fourth epoch and keeps the
best model. The benchmark must not use test data for training decisions, so the
model after the last epoch is used. There is no early stopping and no selection.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Callable, Dict, List

import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset

from model import SimpleNet, SimpleNetConfig, create_model
from shared.dataset_schema import IMAGE_EXTENSIONS
from shared.seed_utils import worker_init_fn

logger = logging.getLogger(__name__)


class ImageDirectory(Dataset):
    """Preprocessed images of one directory, sorted by name."""

    def __init__(self, directory: Path, transform: Callable) -> None:
        self.paths = sorted(
            path
            for path in directory.iterdir()
            if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
        )
        self.transform = transform

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, index: int) -> torch.Tensor:
        with Image.open(self.paths[index]) as image:
            return self.transform(image.convert("RGB"))


def discriminator_loss(
    normal: torch.Tensor, noisy: torch.Tensor, margin: float
) -> torch.Tensor:
    """Truncated L1 loss: normal patches above the margin, noisy ones below it."""
    return (margin - normal).clamp(min=0).mean() + (margin + noisy).clamp(min=0).mean()


class Trainer:
    """Joint training of adaptor and discriminator."""

    def __init__(self, model: SimpleNet, config: SimpleNetConfig) -> None:
        self.model = model
        self.config = config
        self.device = next(model.parameters()).device
        self.optimizers = [
            torch.optim.AdamW(
                model.adaptor.parameters(),
                lr=config.adaptor_lr,
                weight_decay=config.adaptor_weight_decay,
            ),
            torch.optim.Adam(
                model.discriminator.parameters(),
                lr=config.discriminator_lr,
                weight_decay=config.discriminator_weight_decay,
            ),
        ]

    def _noise(self, shape: torch.Size) -> torch.Tensor:
        """Draw Gaussian noise on the CPU, with the random stream of the original.

        The official code first draws the index of one of ``mix_noise = 1`` noise
        levels. The index is always 0, but drawing it advances the generator.
        """
        torch.randint(0, 1, shape[:1])
        return torch.normal(0, self.config.noise_std, shape).to(self.device)

    def step(self, images: torch.Tensor) -> Dict[str, float]:
        """Update both parts once with a batch of images."""
        for optimizer in self.optimizers:
            optimizer.zero_grad()
        normal = self.model.adaptor(self.model.extractor(images.to(self.device)))
        noisy = normal + self._noise(normal.shape)
        # One batch, so BatchNorm sees normal and noisy features together.
        output = self.model.discriminator(torch.cat([normal, noisy]))
        normal_output, noisy_output = output.chunk(2)
        margin = self.config.margin
        loss = discriminator_loss(normal_output, noisy_output, margin)
        loss.backward()
        for optimizer in self.optimizers:
            optimizer.step()
        return {
            "loss": loss.item(),
            "p_true": (normal_output >= margin).float().mean().item(),
            "p_fake": (noisy_output < -margin).float().mean().item(),
        }

    def train_epoch(self, loader: DataLoader) -> Dict[str, float]:
        """Train one epoch and return the means over its batches."""
        self.model.train()
        steps = [self.step(images) for images in loader]
        return {key: sum(s[key] for s in steps) / len(steps) for key in steps[0]}


def make_train_loader(
    directory: Path, transform: Callable, config: SimpleNetConfig
) -> DataLoader:
    """Return shuffled batches of all images; the last one can be smaller."""
    dataset = ImageDirectory(directory, transform)
    if len(dataset) == 0:
        raise ValueError(f"No training images in {directory}")
    return DataLoader(
        dataset,
        batch_size=config.batch_size,
        shuffle=True,
        num_workers=config.num_workers,
        pin_memory=torch.cuda.is_available(),
        worker_init_fn=worker_init_fn,
    )


def train_simplenet(
    train_ok_dir: Path,
    transform: Callable,
    image_size: int,
    config: SimpleNetConfig,
    device: torch.device,
) -> tuple[SimpleNet, List[Dict[str, float]]]:
    """Train on defect-free images and return the final model and a log per epoch.

    The function gets the directory of the training images only; validation and
    test images are out of its reach. Features are computed again in every epoch,
    as in the official code, so the fit time is comparable with it.
    """
    loader = make_train_loader(train_ok_dir, transform, config)
    model = create_model(config, image_size, device)
    trainer = Trainer(model, config)
    logger.info(
        "Training images: %d, batches: %d, epochs: %d",
        len(loader.dataset),
        len(loader),
        config.epochs,
    )
    log = []
    for epoch in range(1, config.epochs + 1):
        values = trainer.train_epoch(loader)
        log.append({"epoch": epoch, **values})
        logger.info(
            "Epoch %3d/%d  loss=%.5f  p_true=%.3f  p_fake=%.3f",
            epoch,
            config.epochs,
            values["loss"],
            values["p_true"],
            values["p_fake"],
        )
    return model.eval(), log
