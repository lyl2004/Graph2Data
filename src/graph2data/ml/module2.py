"""Mode2 model and training module."""

from __future__ import annotations

from dataclasses import asdict

import lightning as L
import torch
from torch import nn
from torch.nn import functional as F

from .config import Module2ModelConfig, Module2TrainConfig


class _ConvBlock(nn.Module):
    def __init__(self, in_channels: int, out_channels: int):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class _UpBlock(nn.Module):
    def __init__(self, in_channels: int, skip_channels: int, out_channels: int):
        super().__init__()
        self.conv = _ConvBlock(in_channels + skip_channels, out_channels)

    def forward(self, x: torch.Tensor, skip: torch.Tensor) -> torch.Tensor:
        upsampled = F.interpolate(x, size=skip.shape[-2:], mode="bilinear", align_corners=False)
        return self.conv(torch.cat([upsampled, skip], dim=1))


class Module2Net(nn.Module):
    def __init__(self, config: Module2ModelConfig):
        super().__init__()
        base = config.base_channels
        self.enc1 = _ConvBlock(config.in_channels, base)
        self.enc2 = _ConvBlock(base, base * 2)
        self.enc3 = _ConvBlock(base * 2, base * 4)
        self.pool = nn.MaxPool2d(2)
        self.bottleneck = _ConvBlock(base * 4, base * 8)
        self.up3 = _UpBlock(base * 8, base * 4, base * 4)
        self.up2 = _UpBlock(base * 4, base * 2, base * 2)
        self.up1 = _UpBlock(base * 2, base, base)
        self.heatmap_head = nn.Conv2d(base, 1, kernel_size=1)
        self.embedding_head = nn.Conv2d(base, config.embedding_dim, kernel_size=1)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        s1 = self.enc1(x)
        s2 = self.enc2(self.pool(s1))
        s3 = self.enc3(self.pool(s2))
        bottleneck = self.bottleneck(self.pool(s3))
        d3 = self.up3(bottleneck, s3)
        d2 = self.up2(d3, s2)
        d1 = self.up1(d2, s1)
        heatmap_logits = self.heatmap_head(d1)
        embeddings = F.normalize(self.embedding_head(d1), dim=1)
        return heatmap_logits, embeddings


class Module2LightningModule(L.LightningModule):
    def __init__(
        self,
        model_config: Module2ModelConfig | None = None,
        train_config: Module2TrainConfig | None = None,
    ):
        super().__init__()
        if isinstance(model_config, dict):
            model_config = Module2ModelConfig(**model_config)
        if isinstance(train_config, dict):
            train_config = Module2TrainConfig(**train_config)
        self.model_config = model_config or Module2ModelConfig()
        self.train_config = train_config or Module2TrainConfig()
        self.save_hyperparameters(
            {
                "model_config": asdict(self.model_config),
                "train_config": asdict(self.train_config),
            }
        )
        self.model = Module2Net(self.model_config)
        self.register_buffer(
            "heatmap_pos_weight",
            torch.tensor([self.model_config.heatmap_pos_weight], dtype=torch.float32),
            persistent=False,
        )

    def forward(self, image: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        return self.model(image)

    def training_step(self, batch, batch_idx: int) -> torch.Tensor:
        losses = self._shared_step(batch, "train")
        return losses["loss"]

    def validation_step(self, batch, batch_idx: int) -> None:
        self._shared_step(batch, "val")

    def configure_optimizers(self):
        return torch.optim.AdamW(
            self.parameters(),
            lr=self.train_config.learning_rate,
            weight_decay=self.train_config.weight_decay,
        )

    def _shared_step(self, batch, prefix: str) -> dict[str, torch.Tensor]:
        heatmap_logits, embeddings = self(batch["image"])
        heatmap_loss = F.binary_cross_entropy_with_logits(
            heatmap_logits,
            batch["heatmap"],
            pos_weight=self.heatmap_pos_weight.to(heatmap_logits.device),
        )
        embedding_loss = _discriminative_embedding_loss(
            embeddings,
            batch["instance_map"],
            batch["valid_mask"],
            self.model_config,
        )
        loss = (
            self.model_config.heatmap_weight * heatmap_loss
            + self.model_config.embedding_weight * embedding_loss
        )
        with torch.no_grad():
            heatmap_recall = _heatmap_recall(heatmap_logits, batch["heatmap"])
            assignment_accuracy = _embedding_assignment_accuracy(
                embeddings,
                batch["instance_map"],
                batch["valid_mask"],
                self.model_config.max_points_per_instance,
            )
        self.log(f"{prefix}/loss", loss, prog_bar=True, batch_size=batch["image"].shape[0])
        self.log(f"{prefix}/heatmap_loss", heatmap_loss, batch_size=batch["image"].shape[0])
        self.log(f"{prefix}/embedding_loss", embedding_loss, batch_size=batch["image"].shape[0])
        self.log(f"{prefix}/heatmap_recall", heatmap_recall, prog_bar=(prefix == "val"), batch_size=batch["image"].shape[0])
        self.log(f"{prefix}/assignment_accuracy", assignment_accuracy, prog_bar=(prefix == "val"), batch_size=batch["image"].shape[0])
        return {"loss": loss, "heatmap_loss": heatmap_loss, "embedding_loss": embedding_loss}


def _discriminative_embedding_loss(
    embeddings: torch.Tensor,
    instance_map: torch.Tensor,
    valid_mask: torch.Tensor,
    config: Module2ModelConfig,
) -> torch.Tensor:
    total = embeddings.new_tensor(0.0)
    active = 0
    for sample_embeddings, sample_instance_map, sample_valid_mask in zip(embeddings, instance_map, valid_mask):
        sample_loss = _sample_embedding_loss(sample_embeddings, sample_instance_map, sample_valid_mask, config)
        if sample_loss is not None:
            total = total + sample_loss
            active += 1
    if active == 0:
        return total
    return total / active


def _sample_embedding_loss(
    embeddings: torch.Tensor,
    instance_map: torch.Tensor,
    valid_mask: torch.Tensor,
    config: Module2ModelConfig,
) -> torch.Tensor | None:
    labels = torch.unique(instance_map[valid_mask])
    labels = labels[labels >= 0]
    if labels.numel() == 0:
        return None

    instance_means = []
    variance_loss = embeddings.new_tensor(0.0)
    for label in labels.tolist():
        member_mask = (instance_map == label) & valid_mask
        member_embeddings = embeddings[:, member_mask].T
        if member_embeddings.shape[0] == 0:
            continue
        if member_embeddings.shape[0] > config.max_points_per_instance:
            stride = max(1, member_embeddings.shape[0] // config.max_points_per_instance)
            member_embeddings = member_embeddings[::stride][: config.max_points_per_instance]
        mean_embedding = member_embeddings.mean(dim=0)
        instance_means.append(mean_embedding)
        distances = torch.norm(member_embeddings - mean_embedding.unsqueeze(0), dim=1)
        variance_loss = variance_loss + torch.mean(F.relu(distances - config.delta_var) ** 2)

    if not instance_means:
        return None

    means = torch.stack(instance_means, dim=0)
    variance_loss = variance_loss / max(1, means.shape[0])
    if means.shape[0] > 1:
        pairwise = torch.cdist(means, means, p=2)
        eye = torch.eye(means.shape[0], device=pairwise.device, dtype=torch.bool)
        pairwise = pairwise[~eye]
        distance_loss = torch.mean(F.relu((2 * config.delta_dist) - pairwise) ** 2)
    else:
        distance_loss = means.new_tensor(0.0)
    reg_loss = torch.mean(torch.norm(means, dim=1))
    return variance_loss + distance_loss + (config.embedding_reg_weight * reg_loss)


def _heatmap_recall(heatmap_logits: torch.Tensor, heatmap_target: torch.Tensor) -> torch.Tensor:
    pred = torch.sigmoid(heatmap_logits) > 0.5
    truth = heatmap_target > 0.5
    true_positive = (pred & truth).sum().float()
    total_positive = truth.sum().float().clamp_min(1.0)
    return true_positive / total_positive


def _embedding_assignment_accuracy(
    embeddings: torch.Tensor,
    instance_map: torch.Tensor,
    valid_mask: torch.Tensor,
    max_points_per_instance: int,
) -> torch.Tensor:
    accuracies = []
    for sample_embeddings, sample_instance_map, sample_valid_mask in zip(embeddings, instance_map, valid_mask):
        labels = torch.unique(sample_instance_map[sample_valid_mask])
        labels = labels[labels >= 0]
        if labels.numel() <= 1:
            continue
        means = []
        active_labels = []
        for label in labels.tolist():
            member_mask = (sample_instance_map == label) & sample_valid_mask
            member_embeddings = sample_embeddings[:, member_mask].T
            if member_embeddings.shape[0] == 0:
                continue
            if member_embeddings.shape[0] > max_points_per_instance:
                stride = max(1, member_embeddings.shape[0] // max_points_per_instance)
                member_embeddings = member_embeddings[::stride][:max_points_per_instance]
            means.append(member_embeddings.mean(dim=0))
            active_labels.append(label)
        if len(means) <= 1:
            continue
        mean_tensor = torch.stack(means, dim=0)
        eval_embeddings = sample_embeddings[:, sample_valid_mask].T
        eval_labels = sample_instance_map[sample_valid_mask]
        distances = torch.cdist(eval_embeddings, mean_tensor, p=2)
        predicted = torch.argmin(distances, dim=1)
        label_lookup = torch.tensor(active_labels, device=predicted.device, dtype=eval_labels.dtype)
        predicted_labels = label_lookup[predicted]
        accuracies.append((predicted_labels == eval_labels).float().mean())
    if not accuracies:
        return embeddings.new_tensor(0.0)
    return torch.stack(accuracies).mean()
