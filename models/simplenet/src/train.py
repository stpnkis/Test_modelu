"""
SimpleNet: feature extractor, adaptor, discriminator and training.

Based on SimpleNet (Liu et al., CVPR 2023). A frozen WideResNet-50-2 provides patch
features of layer2 and layer3. An adaptor (two-layer MLP) projects them, Gaussian
noise added to the projected features creates synthetic anomalies, and a small
discriminator learns to separate both.

This is a reimplementation that differs from the published method:

* binary cross-entropy instead of the truncated L1 loss,
* two-layer adaptor with BatchNorm instead of one linear layer,
* separate optimizer steps for discriminator and adaptor,
* image score 0.7 × maximum + 0.3 × mean instead of the maximum.

Checkpoint: ``{adaptor_state_dict, discriminator_state_dict, config}``
"""

import logging
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.utils.data import DataLoader, Dataset, TensorDataset
from torchvision import models, transforms

logger = logging.getLogger(__name__)

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tiff", ".tif"}

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]

# Default for standalone use; the benchmark allows any number.
MIN_TRAIN_IMAGES = 50


# ── Dataset helpers ──────────────────────────────────────────────────────────


class ImageFolderSimple(Dataset):
    """Images of a directory in sorted order, without labels."""

    def __init__(
        self, root: str | Path, transform: transforms.Compose | None = None
    ) -> None:
        self.paths: list[Path] = sorted(
            p
            for p in Path(root).iterdir()
            if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
        )
        self.transform = transform

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, idx: int) -> torch.Tensor:
        img = Image.open(self.paths[idx]).convert("RGB")
        if self.transform is not None:
            img = self.transform(img)
        return img


def make_transform(image_size: int) -> transforms.Compose:
    """Default transform for standalone use; the benchmark passes its own."""
    return transforms.Compose(
        [
            transforms.Resize((image_size, image_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ]
    )


def make_augment_transform(image_size: int) -> transforms.Compose:
    """Random flips, small rotations and color jitter (standalone use only)."""
    return transforms.Compose(
        [
            transforms.Resize((image_size, image_size)),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomVerticalFlip(p=0.5),
            transforms.RandomRotation(10),
            transforms.ColorJitter(brightness=0.1, contrast=0.1),
            transforms.ToTensor(),
            transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ]
    )


# ── Feature Extractor (frozen backbone) ──────────────────────────────────────


class FeatureExtractor(nn.Module):
    """Concatenate features of several layers of a frozen backbone.

    Smaller feature maps are upsampled to the largest one. For 224 px images and
    layer2 + layer3 the result is ``[B, 1536, 28, 28]``.
    """

    def __init__(
        self,
        backbone_name: str = "wide_resnet50_2",
        layers: list[str] | None = None,
    ) -> None:
        super().__init__()
        self.layers = layers or ["layer2", "layer3"]

        self.backbone = getattr(models, backbone_name)(weights="IMAGENET1K_V1")
        self.backbone.eval()
        for p in self.backbone.parameters():
            p.requires_grad = False

        self._features: dict[str, torch.Tensor] = {}
        for name in self.layers:
            layer = dict(self.backbone.named_children())[name]
            layer.register_forward_hook(self._make_hook(name))

    def _make_hook(self, name: str):
        """Return a forward hook that stores the output of a layer."""

        def hook(_module, _input, output):
            self._features[name] = output

        return hook

    @torch.no_grad()
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Return features ``[B, C, H, W]`` for images ``[B, 3, H, W]``."""
        self._features.clear()
        self.backbone(x)

        target_size: tuple[int, int] | None = None
        for name in self.layers:
            h, w = self._features[name].shape[2:]
            if target_size is None or h * w > target_size[0] * target_size[1]:
                target_size = (h, w)

        aligned: list[torch.Tensor] = []
        for name in self.layers:
            feat = self._features[name]
            if feat.shape[2:] != target_size:
                feat = F.interpolate(
                    feat,
                    size=target_size,
                    mode="bilinear",
                    align_corners=False,
                )
            aligned.append(feat)

        return torch.cat(aligned, dim=1)


# ── SimpleNet components ─────────────────────────────────────────────────────


class Adaptor(nn.Module):
    """Two-layer MLP that projects patch features.

    BatchNorm fixes the scale of the output, so the noise level has the same
    meaning for all datasets.
    """

    def __init__(self, in_dim: int, out_dim: int = 512) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, out_dim),
            nn.BatchNorm1d(out_dim),
            nn.LeakyReLU(0.2),
            nn.Linear(out_dim, out_dim),
            nn.BatchNorm1d(out_dim),
            nn.LeakyReLU(0.2),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class Discriminator(nn.Module):
    """Return one logit per patch; higher means more anomalous."""

    def __init__(self, in_dim: int = 512, hidden_dim: int = 256) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.BatchNorm1d(hidden_dim),
            nn.LeakyReLU(0.2),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


# ── Feature bank extraction ──────────────────────────────────────────────────


def _extract_features(
    extractor: FeatureExtractor,
    dataloader: DataLoader,
    device: torch.device,
) -> tuple[torch.Tensor, int, int]:
    """Return all patch features ``[N, C]`` and the size of the feature map."""
    all_features: list[torch.Tensor] = []
    feat_h = feat_w = 0

    with torch.no_grad():
        for images in dataloader:
            images = images.to(device)
            feats = extractor(images)
            B, C, H, W = feats.shape
            feat_h, feat_w = H, W
            patches = feats.permute(0, 2, 3, 1).reshape(-1, C)
            all_features.append(patches.cpu())

    return torch.cat(all_features, 0), feat_h, feat_w


def build_feature_bank(
    train_dir: str | Path,
    extractor: FeatureExtractor,
    device: torch.device,
    image_size: int,
    batch_size: int,
    n_augment_passes: int = 1,
    benchmark_transform=None,
) -> tuple[torch.Tensor, int, int, int]:
    """Extract the patch features of all training images.

    Args:
        train_dir:         Directory with training images.
        extractor:         Frozen feature extractor.
        device:            Device for the extraction.
        image_size:        Image size of the default transform.
        batch_size:        Batch size for the extraction.
        n_augment_passes:  1 = original images only, more = additional passes with
                           augmentation. Always 1 with a benchmark transform.
        benchmark_transform: Transform of the benchmark, replaces the default.

    Returns:
        ``(feature_bank, feat_h, feat_w, in_channels)``
    """
    if benchmark_transform is not None:
        base_transform = benchmark_transform
        n_augment_passes = 1
    else:
        base_transform = make_transform(image_size)

    base_dataset = ImageFolderSimple(train_dir, transform=base_transform)
    n_workers = min(4, max(1, len(base_dataset)))

    base_loader = DataLoader(
        base_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=n_workers,
        pin_memory=(device.type == "cuda"),
    )

    features, feat_h, feat_w = _extract_features(extractor, base_loader, device)
    all_banks = [features]
    logger.info(f"  Base pass: {features.shape[0]:,} patches (dim={features.shape[1]})")

    if n_augment_passes > 1:
        aug_transform = make_augment_transform(image_size)
        for pass_idx in range(n_augment_passes - 1):
            aug_dataset = ImageFolderSimple(train_dir, transform=aug_transform)
            aug_loader = DataLoader(
                aug_dataset,
                batch_size=batch_size,
                shuffle=False,
                num_workers=n_workers,
                pin_memory=(device.type == "cuda"),
            )
            aug_features, _, _ = _extract_features(extractor, aug_loader, device)
            all_banks.append(aug_features)
            logger.info(
                f"  Augmented pass {pass_idx + 1}: {aug_features.shape[0]:,} patches"
            )

    feature_bank = torch.cat(all_banks, dim=0)
    in_channels = feature_bank.shape[1]
    return feature_bank, feat_h, feat_w, in_channels


# ── Training function ────────────────────────────────────────────────────────


def train_simplenet(
    split_dir: str,
    output_dir: str,
    image_size: int = 256,
    backbone: str = "wide_resnet50_2",
    batch_size: int = 32,
    epochs: int = 200,
    lr: float = 2e-4,
    disc_lr: float = 1e-4,
    noise_std: float = 0.015,
    adaptor_dim: int = 512,
    weight_decay: float = 1e-5,
    patience: int = 30,
    n_augment_passes: int = 1,
    min_train_images: int = 50,
    benchmark_transform=None,
) -> str:
    """Train SimpleNet and return the path of the best checkpoint.

    Each batch updates the discriminator and the adaptor separately:

    1. Discriminator: adapted features have label 0, the same features with noise
       label 1. ``detach`` keeps this loss away from the adaptor.
    2. Adaptor: a fresh forward pass with label 0.

    Args:
        split_dir:          Split directory with ``train/ok/`` (or ``train/good/``).
        output_dir:         Directory for the checkpoints.
        image_size:         Image size of the default transform.
        backbone:           Name of the torchvision backbone.
        batch_size:         Batch size for the feature extraction.
        epochs:             Maximum number of epochs.
        lr:                 Learning rate of the adaptor.
        disc_lr:            Learning rate of the discriminator.
        noise_std:          Standard deviation of the noise on adapted features.
        adaptor_dim:        Output dimension of the adaptor.
        weight_decay:       Weight decay of both optimizers.
        patience:           Epochs without improvement before stopping.
        n_augment_passes:   See ``build_feature_bank``.
        min_train_images:   Minimum number of training images.
        benchmark_transform: Transform of the benchmark, replaces the default.
    """
    split_dir = Path(split_dir)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info(
        f"Training SimpleNet  |  split={split_dir}  backbone={backbone}  "
        f"device={device}"
    )

    train_dir = split_dir / "train" / "ok"
    if not train_dir.is_dir():
        train_dir = split_dir / "train" / "good"
    n_images = sum(
        1
        for p in train_dir.iterdir()
        if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
    )

    if n_images < min_train_images:
        msg = (
            f"\n{'=' * 60}\n"
            f"  TRAINING REJECTED: not enough OK images\n"
            f"  Found:    {n_images} images\n"
            f"  Required: at least {min_train_images}\n"
            f"\n"
            f"  SimpleNet needs ≥ {min_train_images} OK images to build\n"
            f"  a reliable feature bank. With fewer images the model\n"
            f"  cannot learn a stable normal distribution and results\n"
            f"  will be unreliable.\n"
            f"\n"
            f"  Please collect more OK samples and try again.\n"
            f"{'=' * 60}"
        )
        logger.error(msg)
        raise ValueError(msg)

    logger.info(f"Training images: {n_images}")

    # ── Extract the feature bank ─────────────────────────────────────
    layers = ["layer2", "layer3"]
    extractor = FeatureExtractor(backbone, layers).to(device)

    feature_bank, feat_h, feat_w, in_features = build_feature_bank(
        train_dir=train_dir,
        extractor=extractor,
        device=device,
        image_size=image_size,
        batch_size=batch_size,
        n_augment_passes=n_augment_passes,
        benchmark_transform=benchmark_transform,
    )

    logger.info(
        f"Feature bank: {feature_bank.shape[0]:,} patches, "
        f"dim={in_features}, spatial=({feat_h}×{feat_w})"
    )

    del extractor
    if device.type == "cuda":
        torch.cuda.empty_cache()

    # ── Build adaptor and discriminator ──────────────────────────────
    adaptor = Adaptor(in_features, adaptor_dim).to(device)
    discriminator = Discriminator(adaptor_dim).to(device)

    n_params = sum(p.numel() for p in adaptor.parameters()) + sum(
        p.numel() for p in discriminator.parameters()
    )
    logger.info(f"Trainable parameters: {n_params:,}")

    optimizer_adapt = torch.optim.Adam(
        adaptor.parameters(),
        lr=lr,
        weight_decay=weight_decay,
    )
    optimizer_disc = torch.optim.Adam(
        discriminator.parameters(),
        lr=disc_lr,
        weight_decay=weight_decay,
    )

    scheduler_adapt = CosineAnnealingLR(optimizer_adapt, T_max=epochs, eta_min=1e-6)
    scheduler_disc = CosineAnnealingLR(optimizer_disc, T_max=epochs, eta_min=1e-6)

    criterion = nn.BCEWithLogitsLoss()

    # ── Train on the feature bank ────────────────────────────────────
    patch_bs = min(256, len(feature_bank))
    patch_dataset = TensorDataset(feature_bank)
    patch_loader = DataLoader(
        patch_dataset,
        batch_size=patch_bs,
        shuffle=True,
        drop_last=len(feature_bank) > patch_bs,
    )

    adaptor.train()
    discriminator.train()

    best_loss = float("inf")
    patience_counter = 0
    best_epoch = 0
    best_ckpt_path = output_dir / "model_best.pth"
    last_ckpt_path = output_dir / "model.pth"

    logger.info(f"Noise std: {noise_std:.4f}")
    logger.info(
        f"Training: max {epochs} epochs, early stopping patience={patience}, "
        f"patch_batch={patch_bs}, weight_decay={weight_decay}"
    )

    for epoch in range(1, epochs + 1):
        epoch_loss_d = 0.0
        epoch_loss_a = 0.0
        n_batches = 0

        for (batch_feats,) in patch_loader:
            batch_feats = batch_feats.to(device)

            # Discriminator step: detach, otherwise its loss would also train the
            # adaptor and the training collapses.
            adapted = adaptor(batch_feats)
            adapted_detached = adapted.detach()

            noise = torch.randn_like(adapted_detached) * noise_std
            anomaly_feats = adapted_detached + noise

            d_normal = discriminator(adapted_detached)
            d_anomaly = discriminator(anomaly_feats)

            loss_d = criterion(d_normal, torch.zeros_like(d_normal)) + criterion(
                d_anomaly, torch.ones_like(d_anomaly)
            )

            optimizer_disc.zero_grad()
            loss_d.backward()
            torch.nn.utils.clip_grad_norm_(discriminator.parameters(), max_norm=1.0)
            optimizer_disc.step()

            # Adaptor step: fresh forward pass with gradients
            adapted_fresh = adaptor(batch_feats)
            a_normal = discriminator(adapted_fresh)

            loss_a = criterion(a_normal, torch.zeros_like(a_normal))

            optimizer_adapt.zero_grad()
            loss_a.backward()
            torch.nn.utils.clip_grad_norm_(adaptor.parameters(), max_norm=1.0)
            optimizer_adapt.step()

            epoch_loss_d += loss_d.item()
            epoch_loss_a += loss_a.item()
            n_batches += 1

        avg_d = epoch_loss_d / max(n_batches, 1)
        avg_a = epoch_loss_a / max(n_batches, 1)
        total = avg_d + avg_a

        scheduler_adapt.step()
        scheduler_disc.step()

        min_delta = 1e-4
        if total < best_loss - min_delta:
            best_loss = total
            best_epoch = epoch
            patience_counter = 0
            _save_checkpoint(
                best_ckpt_path,
                adaptor,
                discriminator,
                backbone,
                layers,
                adaptor_dim,
                noise_std,
                image_size,
                in_features,
                feat_h,
                feat_w,
            )
        else:
            patience_counter += 1

        if epoch % 10 == 0 or epoch == 1 or epoch == epochs:
            lr_a = scheduler_adapt.get_last_lr()[0]
            lr_d = scheduler_disc.get_last_lr()[0]
            logger.info(
                f"  Epoch {epoch:>3}/{epochs}  "
                f"loss_d={avg_d:.4f}  loss_a={avg_a:.4f}  "
                f"total={total:.4f}  best={best_loss:.4f}  "
                f"lr_a={lr_a:.2e}  lr_d={lr_d:.2e}  "
                f"patience={patience_counter}/{patience}"
            )

        if patience_counter >= patience:
            logger.info(
                f"  Early stopping at epoch {epoch} "
                f"(best epoch: {best_epoch}, best loss: {best_loss:.4f})"
            )
            break

    # The last epoch is stored for comparison only
    _save_checkpoint(
        last_ckpt_path,
        adaptor,
        discriminator,
        backbone,
        layers,
        adaptor_dim,
        noise_std,
        image_size,
        in_features,
        feat_h,
        feat_w,
    )

    logger.info(
        f"Best checkpoint: {best_ckpt_path}  (epoch {best_epoch}, loss={best_loss:.4f})"
    )
    logger.info(f"Last checkpoint: {last_ckpt_path}")
    return str(best_ckpt_path)


def _save_checkpoint(
    path: Path,
    adaptor: Adaptor,
    discriminator: Discriminator,
    backbone: str,
    layers: list[str],
    adaptor_dim: int,
    noise_std: float,
    image_size: int,
    in_features: int,
    feat_h: int,
    feat_w: int,
) -> None:
    """Store adaptor and discriminator weights with their configuration."""
    config = {
        "backbone": backbone,
        "layers": layers,
        "adaptor_dim": adaptor_dim,
        "noise_std": noise_std,
        "image_size": image_size,
        "in_features": in_features,
        "feat_h": feat_h,
        "feat_w": feat_w,
    }
    torch.save(
        {
            "adaptor_state_dict": adaptor.state_dict(),
            "discriminator_state_dict": discriminator.state_dict(),
            "config": config,
        },
        path,
    )


if __name__ == "__main__":
    import argparse

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(message)s",
    )

    parser = argparse.ArgumentParser(
        description="Train SimpleNet model",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--split-dir", type=str, required=True, help="Path to dataset split directory"
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="experiments/train_output",
        help="Path to save model checkpoint and logs",
    )
    parser.add_argument("--image-size", type=int, default=256)
    parser.add_argument("--backbone", type=str, default="wide_resnet50_2")
    parser.add_argument(
        "--batch-size",
        type=int,
        default=32,
        help="Image batch size for feature extraction",
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=200,
        help="Maximum training epochs (early stopping may end sooner)",
    )
    parser.add_argument(
        "--lr", type=float, default=2e-4, help="Adaptor learning rate (Adam)"
    )
    parser.add_argument(
        "--disc-lr",
        type=float,
        default=1e-4,
        help="Discriminator learning rate (Adam), typically lr/2",
    )
    parser.add_argument(
        "--noise-std",
        type=float,
        default=0.015,
        help="Gaussian noise std for synthetic anomalies "
        "(paper default: 0.015; try 0.01–0.05)",
    )
    parser.add_argument(
        "--adaptor-dim",
        type=int,
        default=512,
        help="Output dimension of the 2-layer adaptor MLP",
    )
    parser.add_argument(
        "--weight-decay",
        type=float,
        default=1e-5,
        help="L2 regularization for both optimizers",
    )
    parser.add_argument(
        "--patience",
        type=int,
        default=30,
        help="Early stopping patience (epochs w/o improvement)",
    )
    parser.add_argument(
        "--n-augment-passes",
        type=int,
        default=1,
        help="Feature extraction passes (1=base, >1=base+augmented)",
    )
    parser.add_argument(
        "--min-train-images",
        type=int,
        default=50,
        help="Minimum OK images required to start training",
    )

    args = parser.parse_args()

    ckpt = train_simplenet(
        split_dir=args.split_dir,
        output_dir=args.output_dir,
        image_size=args.image_size,
        backbone=args.backbone,
        batch_size=args.batch_size,
        epochs=args.epochs,
        lr=args.lr,
        disc_lr=args.disc_lr,
        noise_std=args.noise_std,
        adaptor_dim=args.adaptor_dim,
        weight_decay=args.weight_decay,
        patience=args.patience,
        n_augment_passes=args.n_augment_passes,
        min_train_images=args.min_train_images,
    )
    print(f"\nModel checkpoint: {ckpt}")
