import os
import re
import random
from dataclasses import asdict
from datetime import datetime
from pathlib import Path
from collections import defaultdict

import matplotlib.pyplot as plt
import matplotlib
import numpy as np
import torch
import wandb
from torch.utils.data import DataLoader
import torch.nn.functional as F
import torch.nn as nn

from tqdm import tqdm

from .config import Config, GANConfig, CycleGANConfig, ThetaCycleGANConfig
from .dataset import (
    ContrastDataset,
    PairedSliceDataset,
    VolumeSliceDataset,
    sessions_from_csv,
)
from .losses import PatchNCELoss, ReLULoss, LinearT1PDLoss, ThetaNCELoss
from .modules import (
    Patchifier,
    UNet,
    UNetWithAttention,
    PatchClassifier,
    MultiContrastFusionNet,
    FixedInputFusionNet,
    FiLMUNet,
    ThetaEncoder,
)
from .utils import (
    generate_quant_cmap,
    calculate_features_for_contrastive_loss,
    synthesize_mri,
    drop_contrasts,
    holdout_one,
)

ACQ_CONT_KEYS = [
    "InversionTime",
    "RepetitionTime",
    "EchoTime",
    "FlipAngle",
    "MagneticFieldStrength",
]
ACQ_SCALES = {
    "InversionTime": 3.0,
    "RepetitionTime": 5.0,
    "EchoTime": 0.1,
    "FlipAngle": 90.0,
    "MagneticFieldStrength": 3.0,
}
ACQ_KEYS = [
    "PulseSequenceType",
    "InversionTime",
    "RepetitionTime",
    "EchoTime",
    "FlipAngle",
    "MagneticFieldStrength",
]
LOG_KEYS = ["InversionTime", "RepetitionTime", "EchoTime"]
N_SEQ_TYPES = 4
COND_CH = N_SEQ_TYPES + 2 * len(ACQ_CONT_KEYS)  # = 14
# Generators with the multi-contrast call G(images [B,C,H,W], mask, conditions, exists)
FUSION_GENERATORS = ("fusion", "fixed_fusion")

matplotlib.use("Agg")  # Non-interactive backend

models = {
    "unet": lambda model_options: UNet(**model_options),
    "unet_with_attention": lambda model_options: UNetWithAttention(**model_options),
    "simple_unet": lambda model_options: UNet(**model_options),
    "patch_classifier": lambda model_options: PatchClassifier(**model_options),
    "fusion": lambda model_options: MultiContrastFusionNet(**model_options),
    "fixed_fusion": lambda model_options: FixedInputFusionNet(**model_options),
    "film_unet": lambda model_options: FiLMUNet(**model_options),
}

optimizers = {
    "adam": lambda model, lr: torch.optim.Adam(model.parameters(), lr=lr),
    "sgd": lambda model, lr: torch.optim.SGD(model.parameters(), lr=lr),
}

loss_functions = {
    "recon_mse": lambda: torch.nn.MSELoss(),
    "cross_recon_mse": lambda: torch.nn.MSELoss(),
    "recon_l1": lambda: torch.nn.L1Loss(),
    "cross_recon_l1": lambda: torch.nn.L1Loss(),
    "relu": lambda: ReLULoss(),
    "contrastive": lambda: PatchNCELoss(),
    "linear_t1_pd": lambda: LinearT1PDLoss(),
    "adversarial": lambda: torch.nn.MSELoss(),  # least-squares GAN, as in CycleGAN
    "adversarial_x": lambda: torch.nn.MSELoss(),
    "physics": lambda: torch.nn.L1Loss(),
    "cycle": lambda: torch.nn.L1Loss(),
    "theta_nce": lambda: ThetaNCELoss(),
    "theta_cycle": lambda: torch.nn.L1Loss(),
}

_FROM_CONFIG = object()  # sentinel: None is a valid normalization_method


def make_dataset(
    config,
    mode,
    dataset_path=None,
    contrasts=None,
    normalization_method=_FROM_CONFIG,
    with_params=True,
    paired=False,
    dataset_type=None,
):
    """Dataset for one split, of the type set by config.dataset_type.

    sliced : ContrastDataset(<dataset_path>/<mode>/...); paired -> PairedSliceDataset
    volume : VolumeSliceDataset(<dataset_path>/<mode>.csv); paired -> slices_per_item=2.
             Outside training, slices are fixed per item (seeded), so validation losses are
             comparable between validation passes.
    Both return the same item format, so run_batch does not depend on the type.
    """
    dataset_type = dataset_type or config.dataset_type
    path = dataset_path or config.dataset_path
    contrasts = contrasts or config.contrasts
    norm = (
        config.normalization_method
        if normalization_method is _FROM_CONFIG
        else normalization_method
    )
    if dataset_type == "volume":
        return VolumeSliceDataset(
            sessions_from_csv(os.path.join(path, f"{mode}.csv")),
            contrasts=contrasts,
            orientations=config.orientations,
            normalization_method=norm,
            with_params=with_params,
            sampler_gives_contrast=False,
            slices_per_item=2 if paired else 1,
            items_per_session=config.items_per_session,
            min_foreground=config.min_foreground,
            seed=None if mode == "train" else config.seed,
        )
    if dataset_type != "sliced":
        raise ValueError(f"unknown dataset_type {dataset_type!r}")
    dataset = ContrastDataset(
        dataset_dir=path,
        contrasts=contrasts,
        orientations=config.orientations,
        mode=mode,
        normalization_method=norm,
        with_params=with_params,
        sampler_gives_contrast=False,
    )
    return PairedSliceDataset(dataset) if paired else dataset


class SynthModel:
    def __init__(self, config_file_path, pretrained_weights=None):
        self.config_file_path = config_file_path
        self.config = Config.from_yaml(self.config_file_path)

        # Set up output directory
        self.run_name = (
            self.config.run_name + "_" if self.config.run_name is not None else ""
        )
        self.name = f"{self.config.model}_{self.run_name}{datetime.now().strftime('%Y-%m-%d_%H-%M-%S')}"
        self.output_dir = Path(self.config.output_dir) / self.name
        self.output_dir.mkdir(parents=True, exist_ok=True)

        # Create model and dataset/dataloaders
        self.model = models[self.config.model](self.config.model_options)
        if pretrained_weights is not None:
            self.model.load_state_dict(torch.load(pretrained_weights))

        # Only needed for contrastive losses
        self.patchifier = Patchifier(
            in_ch=self.config.patchifier_options["in_ch"],
            out_ch=self.config.patchifier_options["out_ch"],
        )
        self.device = torch.device(self.config.device)

        self.channel_names = ["T1", "T2", "PD"]
        self.pulse_sequence_type_names = ["MPRAGE", "SE", "GRE", "FLAIR"]
        self.losses = self.config.losses
        self.loss_weights = self.config.loss_weights
        self.reconstruct = self.config.reconstruct

    def synthesize_mri(self, outputs, acq_params, exists, masks):
        """Generate synthetic MRI from model outputs and acquisition parameters."""
        synth_outputs = torch.zeros(
            outputs.shape[0], outputs.shape[2], outputs.shape[3], device=outputs.device
        )
        for i in range(outputs.shape[0]):
            if exists[i]:
                acq_params_img = {k: v[i] for k, v in acq_params.items()}
                synthesized_image = synthesize_mri(
                    outputs[i, 0, :, :],
                    outputs[i, 1, :, :],
                    outputs[i, 2, :, :],
                    acq_params_img,
                )
                synthesized_image = synthesized_image * masks[i]
                synth_outputs[i] = synthesized_image.unsqueeze(0)
            else:
                synth_outputs[i] = torch.ones_like(outputs[i, 0, :, :])
        return synth_outputs

    def _normalize_synth(self, synth):
        """Per-slice 99.99th-percentile scaling + clip, as the dataset does: [B, H, W]."""
        p = torch.quantile(synth.flatten(1), 0.9999, dim=1).view(-1, 1, 1)
        return (synth / (p + 1e-5)).clamp(0.0, 5.0)

    def _forward_pass(self, images, masks, acq_params, exists):
        """Forward through model + synthesize outputs."""
        outputs = self.model(images, masks)
        outputs = outputs * masks
        synth_outputs = self._normalize_synth(
            self.synthesize_mri(outputs, acq_params, exists, masks).to(self.device)
        )
        return outputs, synth_outputs

    def _sample_cross_contrasts(self, batch, contrast_idx):
        """Pick random valid other contrasts for cross reconstruction."""
        available = torch.stack([b["exists"] for b in batch], dim=-1)
        other_ids = [
            np.random.choice(
                np.setdiff1d(
                    np.where(row == 1)[0], [batch[contrast_idx]["contrast_id"][i]]
                )
            )
            for i, row in enumerate(available)
        ]
        return other_ids

    def _compute_losses(
        self,
        outputs,
        synth_outputs,
        images,
        exists,
        cross_outputs,
        cross_images,
        cross_exists,
    ):
        """Compute all active losses into a dict."""
        loss_dict = {k: torch.tensor(0.0, device=self.device) for k in self.losses}
        counts = defaultdict(
            int
        )  # number of terms per reconstruction loss -> mean, not sum

        if "recon_mse" in self.losses or "recon_l1" in self.losses:
            for i in range(len(synth_outputs)):
                if exists[i]:
                    crit = "recon_mse" if "recon_mse" in self.losses else "recon_l1"
                    loss_dict[crit] += self.loss_functions[crit](
                        synth_outputs[i], images[i].squeeze(0)
                    )
                    counts[crit] += 1

        if "cross_recon_mse" in self.losses or "cross_recon_l1" in self.losses:
            for i in range(len(cross_outputs)):
                if cross_exists[i]:
                    crit = (
                        "cross_recon_mse"
                        if "cross_recon_mse" in self.losses
                        else "cross_recon_l1"
                    )
                    loss_dict[crit] += self.loss_functions[crit](
                        cross_outputs[i], cross_images[i].squeeze(0)
                    )
                    counts[crit] += 1

        for crit, n_terms in counts.items():
            loss_dict[crit] = loss_dict[crit] / n_terms

        if "relu" in self.losses:
            t1, t2, pd = outputs[:, 0], outputs[:, 1], outputs[:, 2]
            loss_dict["relu"] += self.loss_functions["relu"](t1, t2, pd)

        if "linear_t1_pd" in self.losses:
            t1, pd = outputs[:, 0], outputs[:, 2]
            loss_dict["linear_t1_pd"] += self.loss_functions["linear_t1_pd"](t1, pd)

        if "contrastive" in self.losses:
            # Reshape from B*3 x 3 x 224 x 244 to list of 3 [B x 3 x 224 x 244]
            outputs = outputs.view(
                3, -1, outputs.shape[1], outputs.shape[2], outputs.shape[3]
            )
            images = images.view(
                3, -1, images.shape[1], images.shape[2], images.shape[3]
            )
            exists = exists.view(3, -1).T

            # Turn first dimension into list
            outputs = [outputs[i] for i in range(outputs.shape[0])]
            images = [images[i] for i in range(images.shape[0])]

            query, pos, neg = calculate_features_for_contrastive_loss(
                self.patchifier, outputs, images, exists
            )
            loss_dict["contrastive"] += self.loss_functions["contrastive"](
                query, pos, neg
            )

        # Weighted sum
        total_loss = sum(
            self.loss_weights[name] * loss for name, loss in loss_dict.items()
        )
        return total_loss, loss_dict

    def _make_plots(
        self,
        batch,
        batch_images,
        batch_outputs,
        batch_synth_outputs,
        batch_exists,
        batch_pulse_seq_types,
        batch_cross_synth_outputs=None,
        batch_cross_images=None,
        batch_cross_pulse_seq_types=None,
        batch_cross_contrast_name=None,
        intra_modality_plot_path=None,
        cross_modality_plot_path=None,
    ):
        """
        Replicates the original plotting behavior:
        - Intra-modality: 3x5 grid (original image, 3 output channels, synthesized)
        - Cross-modality: 3x6 grid (original image, 3 output channels, cross-synthesized, cross-target)

        Expects the same inputs that were available inside run_batch().
        You can pass lists (per-contrast) for images/outputs/exists/etc.; this function will stack as needed.
        """
        # Ensure we have stacked tensors exactly as the original code expects
        batch_images_stack = torch.stack(batch_images, dim=0).squeeze(2)  # [C, B, H, W]
        batch_outputs_stack = torch.stack(batch_outputs, dim=0)  # [C, B, 3, H, W]
        exists_stack = torch.stack(batch_exists, dim=0)  # [C, B]

        # Handle synth stacks (might already be stacked upstream)
        if isinstance(batch_synth_outputs, list):
            batch_synth_outputs_stack = torch.stack(
                batch_synth_outputs, dim=0
            )  # [C, B, H, W]
        else:
            batch_synth_outputs_stack = batch_synth_outputs  # [C, B, H, W]

        # ------------------------------
        # Intra-modality (3 x 5 figure)
        # ------------------------------
        if intra_modality_plot_path is not None:
            fig, axes = plt.subplots(3, 5, figsize=(12, 8))
            for i in range(3):
                # Pick a random row of batch_exists where column i is 1
                idx = np.random.choice(np.where(exists_stack[i] == 1)[0])

                # Column 0: Original
                im = axes[i, 0].imshow(
                    batch_images_stack[i][idx].cpu().numpy().squeeze(), cmap="gray"
                )
                axes[i, 0].set_title(
                    f"Original {batch[i]['contrast_name'][idx]}", fontsize=10
                )
                axes[i, 0].axis("off")
                fig.colorbar(
                    im, ax=axes[i, 0], fraction=0.046, pad=0.04, location="bottom"
                )

                # Columns 1-3: Model output channels (T1, T2, PD)
                for j in range(3):
                    channel = (
                        batch_outputs_stack[i][idx][j].detach().cpu().numpy().squeeze()
                    )
                    channel_min = channel.min()
                    channel_max = channel.max()

                    # Get quant cmap
                    if j == 0:
                        channel_min = 0
                        channel_max = 4  # seconds; CSF T1 is ~4 s at 3T
                        channel, cmap = generate_quant_cmap(
                            "T1", channel, channel_min, channel_max
                        )
                    elif j == 1:
                        channel_min = 0
                        channel_max = 0.25
                        channel, cmap = generate_quant_cmap(
                            "T2", channel, channel_min, channel_max
                        )
                    elif j == 2:
                        cmap = "gray"

                    im = axes[i, j + 1].imshow(
                        channel, cmap=cmap, vmin=channel_min, vmax=channel_max
                    )
                    axes[i, j + 1].set_title(
                        f"Output Channel {self.channel_names[j]}", fontsize=10
                    )
                    axes[i, j + 1].axis("off")
                    fig.colorbar(
                        im,
                        ax=axes[i, j + 1],
                        fraction=0.046,
                        pad=0.04,
                        location="bottom",
                    )

                # Column 4: Synthesized (same-contrast)
                im = axes[i, 4].imshow(
                    batch_synth_outputs_stack[i][idx].detach().cpu().numpy().squeeze(),
                    cmap="gray",
                )
                axes[i, 4].set_title(
                    f"Synthesized\nSequence Type: {self.pulse_sequence_type_names[batch_pulse_seq_types[i][idx]]}",
                    fontsize=10,
                )
                axes[i, 4].axis("off")
                fig.colorbar(
                    im, ax=axes[i, 4], fraction=0.046, pad=0.04, location="bottom"
                )

            plt.tight_layout()
            plt.savefig(intra_modality_plot_path)
            plt.close(fig)

        # ---------------------------------
        # Cross-modality (3 x 6 figure)
        # ---------------------------------
        if cross_modality_plot_path is not None:
            # Cross tensors may arrive as lists; stack to match original shape usage.
            if isinstance(batch_cross_synth_outputs, list):
                batch_cross_synth_outputs_stack = torch.stack(
                    batch_cross_synth_outputs, dim=0
                )  # [C, B, H, W]
            else:
                batch_cross_synth_outputs_stack = (
                    batch_cross_synth_outputs  # [C, B, H, W]
                )

            if isinstance(batch_cross_images, list):
                batch_cross_images_stack = torch.stack(
                    batch_cross_images, dim=0
                ).squeeze(2)  # [C, B, H, W]
            else:
                batch_cross_images_stack = batch_cross_images  # [C, B, H, W]

            fig, axes = plt.subplots(3, 6, figsize=(12, 8))
            for i in range(3):
                # Pick a random row of batch_exists where column i is 1
                idx = np.random.choice(np.where(exists_stack[i] == 1)[0])

                # Column 0: Original + seq type
                im = axes[i, 0].imshow(
                    batch_images_stack[i][idx].cpu().numpy().squeeze(), cmap="gray"
                )
                axes[i, 0].set_title(
                    f"Original {batch[i]['contrast_name'][idx]}\n"
                    f"Sequence Type: {self.pulse_sequence_type_names[batch_pulse_seq_types[i][idx]]}",
                    fontsize=10,
                )
                axes[i, 0].axis("off")
                fig.colorbar(
                    im, ax=axes[i, 0], fraction=0.046, pad=0.04, location="bottom"
                )

                # Columns 1-3: Model output channels (T1, T2, PD)
                for j in range(3):
                    channel = (
                        batch_outputs_stack[i][idx][j].detach().cpu().numpy().squeeze()
                    )
                    channel_min = channel.min()
                    channel_max = channel.max()

                    # Get quant cmap
                    if j == 0:
                        channel_min = 0
                        channel_max = 4  # seconds; CSF T1 is ~4 s at 3T
                        channel, cmap = generate_quant_cmap(
                            "T1", channel, channel_min, channel_max
                        )
                    elif j == 1:
                        channel_min = 0
                        channel_max = 0.25
                        channel, cmap = generate_quant_cmap(
                            "T2", channel, channel_min, channel_max
                        )
                    elif j == 2:
                        cmap = "gray"

                    im = axes[i, j + 1].imshow(
                        channel, cmap=cmap, vmin=channel_min, vmax=channel_max
                    )
                    axes[i, j + 1].set_title(
                        f"Output Channel {self.channel_names[j]}", fontsize=10
                    )
                    axes[i, j + 1].axis("off")
                    fig.colorbar(
                        im,
                        ax=axes[i, j + 1],
                        fraction=0.046,
                        pad=0.04,
                        location="bottom",
                    )

                # Column 4: Cross-synthesized
                im = axes[i, 4].imshow(
                    batch_cross_synth_outputs_stack[i][idx]
                    .detach()
                    .cpu()
                    .numpy()
                    .squeeze(),
                    cmap="gray",
                )
                axes[i, 4].set_title("Synthesized", fontsize=10)
                axes[i, 4].axis("off")
                fig.colorbar(
                    im, ax=axes[i, 4], fraction=0.046, pad=0.04, location="bottom"
                )

                # Column 5: Cross-target + seq type
                im = axes[i, 5].imshow(
                    batch_cross_images_stack[i][idx].cpu().numpy().squeeze(),
                    cmap="gray",
                )
                axes[i, 5].set_title(
                    f"Target {batch_cross_contrast_name[i][idx]}\n"
                    f"Sequence Type: {self.pulse_sequence_type_names[batch_cross_pulse_seq_types[i][idx]]}",
                    fontsize=10,
                )
                axes[i, 5].axis("off")
                fig.colorbar(
                    im, ax=axes[i, 5], fraction=0.046, pad=0.04, location="bottom"
                )

            plt.tight_layout()
            plt.savefig(cross_modality_plot_path)
            plt.close(fig)

        plt.clf()
        plt.cla()

    def run_batch(
        self,
        batch,
        step,
        mode="train",
        intra_modality_plot_path=None,
        cross_modality_plot_path=None,
    ):
        """Run and log a single batch for training/validation."""
        train_mode = mode == "train"
        self.model.train(train_mode)
        self.patchifier.train(train_mode)

        all_outputs, all_synth, all_cross_outputs, all_cross_images, all_cross_ids = (
            [],
            [],
            [],
            [],
            [],
        )
        all_images, all_exists, all_cross_exists, all_masks = [], [], [], []
        all_acq_params, all_cross_acq_params = [], []

        # Forward each contrast separately
        if self.config.model == "unet_with_attention":
            outputs_contrast, exists_contrast = [], []
            for contrast_idx in range(len(batch)):
                images, exists, masks = (
                    batch[contrast_idx]["image"].to(self.device),
                    batch[contrast_idx]["exists"],
                    batch[contrast_idx]["mask"].to(self.device),
                )
                contrast_names = batch[contrast_idx]["contrast_name"]
                acq_params = {
                    k: v
                    for k, v in batch[contrast_idx].items()
                    if k
                    in [
                        "PulseSequenceType",
                        "InversionTime",
                        "RepetitionTime",
                        "EchoTime",
                        "FlipAngle",
                        "MagneticFieldStrength",
                    ]
                }
                output = self.model(images, masks)
                outputs_contrast.append(output)
                exists_contrast.append(
                    exists[:, None, None, None].repeat(
                        1, 1, images.shape[2], images.shape[3]
                    )
                )

                # Collect
                all_outputs.append(output)
                all_exists.append(exists)
                all_images.append(images)
                all_acq_params.append(acq_params)
                all_masks.append(masks)

            outputs_contrast = torch.stack(outputs_contrast, dim=1)  # [B, C, P, H, W]
            params = outputs_contrast.permute(0, 2, 1, 3, 4)  # [B, P, C, H, W]
            params = list(params.unbind(dim=1))  # list of P tensors [B, C, H, W]
            exists_contrast = torch.stack(
                exists_contrast, dim=1
            ).squeeze()  # [B, C, H, W]
            exists_contrast = exists_contrast.to(self.device)

            # Fuse with attention mechanism
            outputs = self.model.fuse(params, exists_contrast)

            for contrast_idx in range(len(batch)):
                # Pick cross-contrast
                acq_params = {
                    k: v
                    for k, v in batch[contrast_idx].items()
                    if k
                    in [
                        "PulseSequenceType",
                        "InversionTime",
                        "RepetitionTime",
                        "EchoTime",
                        "FlipAngle",
                        "MagneticFieldStrength",
                    ]
                }
                cross_ids = self._sample_cross_contrasts(batch, contrast_idx)
                cross_images = torch.stack(
                    [batch[c]["image"][i] for i, c in enumerate(cross_ids)]
                ).to(self.device)
                cross_exists = torch.stack(
                    [batch[c]["exists"][i] for i, c in enumerate(cross_ids)]
                )
                cross_masks = torch.stack(
                    [batch[c]["mask"][i] for i, c in enumerate(cross_ids)]
                ).to(self.device)
                cross_acq = {
                    k: torch.stack([batch[c][k][i] for i, c in enumerate(cross_ids)])
                    for k in acq_params
                }

                synth_outputs = self._normalize_synth(
                    self.synthesize_mri(
                        outputs,
                        all_acq_params[contrast_idx],
                        all_exists[contrast_idx],
                        all_masks[contrast_idx],
                    ).to(self.device)
                )
                cross_outputs = self._normalize_synth(
                    self.synthesize_mri(
                        outputs, cross_acq, cross_exists, cross_masks
                    ).to(self.device)
                )
                all_synth.append(synth_outputs)
                all_cross_outputs.append(cross_outputs)
                all_cross_images.append(cross_images)
                all_cross_exists.append(cross_exists)
                all_cross_acq_params.append(cross_acq)
                all_cross_ids.append(cross_ids)

        elif self.config.model == "simple_unet":
            for contrast_idx in range(len(batch)):
                images = torch.cat(
                    [batch[c]["image"].to(self.device) for c in range(len(batch))],
                    dim=1,
                )
                exists, masks = (
                    batch[contrast_idx]["exists"],
                    batch[contrast_idx]["mask"].to(self.device),
                )
                acq_params = {
                    k: v
                    for k, v in batch[contrast_idx].items()
                    if k
                    in [
                        "PulseSequenceType",
                        "InversionTime",
                        "RepetitionTime",
                        "EchoTime",
                        "FlipAngle",
                        "MagneticFieldStrength",
                    ]
                }

                outputs, synth_outputs = self._forward_pass(
                    images, masks, acq_params, exists
                )
                if batch[contrast_idx]["contrast_name"][0] not in self.reconstruct:
                    synth_outputs = torch.ones_like(synth_outputs)
                    images[:, contrast_idx, :, :] = torch.ones_like(
                        images[:, contrast_idx, :, :]
                    )

                # Pick cross-contrast
                cross_ids = self._sample_cross_contrasts(batch, contrast_idx)
                cross_images = torch.cat(
                    [batch[c]["image"].to(self.device) for c in range(len(batch))],
                    dim=1,
                )
                cross_exists = torch.stack(
                    [batch[c]["exists"][i] for i, c in enumerate(cross_ids)]
                )
                cross_masks = torch.stack(
                    [batch[c]["mask"][i] for i, c in enumerate(cross_ids)]
                ).to(self.device)
                cross_acq = {
                    k: torch.stack([batch[c][k][i] for i, c in enumerate(cross_ids)])
                    for k in acq_params
                }

                cross_outputs = self._normalize_synth(
                    self.synthesize_mri(
                        outputs, cross_acq, cross_exists, cross_masks
                    ).to(self.device)
                )

                images = batch[contrast_idx]["image"].to(self.device)
                cross_images = torch.stack(
                    [batch[c]["image"][i] for i, c in enumerate(cross_ids)]
                ).to(self.device)

                for i, c in enumerate(cross_ids):
                    if batch[c]["contrast_name"][i] not in self.reconstruct:
                        cross_images[i] = torch.ones_like(cross_images[i])
                        cross_outputs[i] = torch.ones_like(cross_outputs[i])

                # Collect
                all_outputs.append(outputs)
                all_synth.append(synth_outputs)
                all_cross_outputs.append(cross_outputs)
                all_cross_images.append(cross_images)
                all_exists.append(exists)
                all_cross_exists.append(cross_exists)
                all_images.append(images)
                all_acq_params.append(acq_params)
                all_cross_acq_params.append(cross_acq)
                all_cross_ids.append(cross_ids)

        else:
            for contrast_idx in range(len(batch)):
                images, exists, masks = (
                    batch[contrast_idx]["image"].to(self.device),
                    batch[contrast_idx]["exists"],
                    batch[contrast_idx]["mask"].to(self.device),
                )
                acq_params = {
                    k: v
                    for k, v in batch[contrast_idx].items()
                    if k
                    in [
                        "PulseSequenceType",
                        "InversionTime",
                        "RepetitionTime",
                        "EchoTime",
                        "FlipAngle",
                        "MagneticFieldStrength",
                    ]
                }
                contrast_names = batch[contrast_idx]["contrast_name"]

                outputs, synth_outputs = self._forward_pass(
                    images, masks, acq_params, exists
                )

                # Pick cross-contrast
                cross_ids = self._sample_cross_contrasts(batch, contrast_idx)
                cross_images = torch.stack(
                    [batch[c]["image"][i] for i, c in enumerate(cross_ids)]
                ).to(self.device)
                cross_exists = torch.stack(
                    [batch[c]["exists"][i] for i, c in enumerate(cross_ids)]
                )
                cross_masks = torch.stack(
                    [batch[c]["mask"][i] for i, c in enumerate(cross_ids)]
                ).to(self.device)
                cross_acq = {
                    k: torch.stack([batch[c][k][i] for i, c in enumerate(cross_ids)])
                    for k in acq_params
                }
                cross_contrast_names = [
                    batch[c]["contrast_name"][i] for i, c in enumerate(cross_ids)
                ]

                cross_outputs = self._normalize_synth(
                    self.synthesize_mri(
                        outputs, cross_acq, cross_exists, cross_masks
                    ).to(self.device)
                )

                # Collect
                all_outputs.append(outputs)
                all_synth.append(synth_outputs)
                all_cross_outputs.append(cross_outputs)
                all_cross_images.append(cross_images)
                all_exists.append(exists)
                all_cross_exists.append(cross_exists)
                all_images.append(images)
                all_acq_params.append(acq_params)
                all_cross_acq_params.append(cross_acq)
                all_cross_ids.append(cross_ids)

        # Losses
        total_loss, loss_dict = self._compute_losses(
            outputs=torch.cat(all_outputs),
            synth_outputs=torch.cat(all_synth),
            images=torch.cat(all_images),
            exists=torch.cat(all_exists),
            cross_outputs=torch.cat(all_cross_outputs),
            cross_images=torch.cat(all_cross_images),
            cross_exists=torch.cat(all_cross_exists),
        )

        if train_mode:
            self.optimizer.zero_grad()
            total_loss.backward()
            self.optimizer.step()
            for k, v in loss_dict.items():
                wandb.log({f"train/{k}": v.item()}, step=step)

        if intra_modality_plot_path is not None or cross_modality_plot_path is not None:
            # Grab metadata from batch (assuming dataset provides these keys)
            batch_pulse_seq_types = [b["PulseSequenceType"] for b in batch]
            batch_cross_pulse_seq_types = [
                cross_acq["PulseSequenceType"] for cross_acq in all_cross_acq_params
            ]  # adjust if different
            batch_cross_contrast_name = [
                [batch[i]["contrast_name"][0] for i in cross_ids]
                for cross_ids in all_cross_ids
            ]

            self._make_plots(
                batch=batch,
                batch_images=all_images,
                batch_outputs=all_outputs,
                batch_synth_outputs=all_synth,
                batch_exists=all_exists,
                batch_pulse_seq_types=batch_pulse_seq_types,
                batch_cross_synth_outputs=all_cross_outputs,
                batch_cross_images=all_cross_images,
                batch_cross_pulse_seq_types=batch_cross_pulse_seq_types,
                batch_cross_contrast_name=batch_cross_contrast_name,
                intra_modality_plot_path=intra_modality_plot_path,
                cross_modality_plot_path=cross_modality_plot_path,
            )

        return total_loss.item(), {k: v.item() for k, v in loss_dict.items()}

    def train(self):
        """Main training and validation loop for the model."""

        # Seed random number generators for reproducibility
        torch.manual_seed(self.config.seed)
        torch.cuda.manual_seed(self.config.seed)
        random.seed(self.config.seed)
        np.random.seed(self.config.seed)

        # Set up datasets/dataloaders (sliced or volume, per config.dataset_type)
        train_dataset = make_dataset(self.config, "train")
        valid_dataset = make_dataset(self.config, "valid")

        train_loader = DataLoader(
            train_dataset,
            batch_size=self.config.batch_size,
            shuffle=True,
            num_workers=8,
        )
        valid_loader = DataLoader(
            valid_dataset,
            batch_size=self.config.batch_size,
            shuffle=True,
            num_workers=8,
        )

        # Set up losses and optimizer
        self.loss_functions = {
            loss_fn: loss_functions[loss_fn]() for loss_fn in self.config.losses
        }
        self.loss_weights = dict(
            zip(self.loss_functions.keys(), self.config.loss_weights)
        )
        self.optimizer = optimizers[self.config.optimizer](
            self.model, self.config.learning_rate
        )

        self.model.to(self.config.device)
        self.patchifier.to(self.config.device)

        # Initialize wandb for training
        wandb.login()
        wandb.init(
            project=self.config.project_name,
            config=asdict(self.config),
            dir=str(self.output_dir),
            name=self.name,
            mode=self.config.wandb_mode,
            notes=self.config.notes,
        )
        print(
            f"Running with config {self.config_file_path} and output directory {self.output_dir}..."
        )

        # Training loop
        best_valid_loss = float("inf")
        validation_check = 0
        for epoch in range(self.config.num_epochs):
            for batch_num, batch in enumerate(
                tqdm(
                    train_loader,
                    desc=f"Train (Epoch {epoch + 1}/{self.config.num_epochs})",
                )
            ):
                self.optimizer.zero_grad()

                # Plot something every 100 batches
                intra_modality_plot_path = (
                    self.output_dir
                    / f"intra_modality_epoch_{epoch}_batch_{batch_num}.png"
                    if batch_num % 100 == 0
                    else None
                )
                cross_modality_plot_path = (
                    self.output_dir
                    / f"cross_modality_epoch_{epoch}_batch_{batch_num}.png"
                    if batch_num % 100 == 0
                    else None
                )

                self.run_batch(
                    batch,
                    batch_num + epoch * len(train_loader),
                    mode="train",
                    intra_modality_plot_path=intra_modality_plot_path,
                    cross_modality_plot_path=cross_modality_plot_path,
                )

                if batch_num % 100 == 0:
                    wandb.log(
                        {
                            "train/intra_modality_examples": wandb.Image(
                                str(intra_modality_plot_path)
                            ),
                            "train/cross_modality_examples": wandb.Image(
                                str(cross_modality_plot_path)
                            ),
                        },
                        step=batch_num + epoch * len(train_loader),
                    )

                # Validation step
                if (batch_num + 1) % self.config.validate_every_n_batches == 0 or (
                    (batch_num + 1) == len(train_loader)
                    and self.config.validate_every_n_batches > len(train_loader)
                ):
                    sum_valid_loss = 0.0
                    sum_valid_losses = [0.0 for _ in self.loss_functions]
                    with torch.no_grad():
                        for valid_batch_num, valid_batch in enumerate(
                            tqdm(valid_loader, desc="Valid")
                        ):
                            valid_total_loss, valid_loss_dict = self.run_batch(
                                valid_batch,
                                valid_batch_num + epoch * len(valid_loader),
                                mode="valid",
                            )
                            sum_valid_loss += valid_total_loss
                            for i, (loss, value) in enumerate(valid_loss_dict.items()):
                                sum_valid_losses[i] += value

                    total_valid_loss_avg = sum_valid_loss / len(valid_loader)
                    total_valid_losses_avg = [
                        loss / len(valid_loader) for loss in sum_valid_losses
                    ]
                    wandb.log(
                        {"valid/total_loss": total_valid_loss_avg},
                        step=batch_num + epoch * len(train_loader),
                    )
                    for i, (loss_fn_name, loss_fn) in enumerate(
                        self.loss_functions.items()
                    ):
                        wandb.log(
                            {f"valid/{loss_fn_name}": total_valid_losses_avg[i]},
                            step=batch_num + epoch * len(train_loader),
                        )

                    if total_valid_loss_avg < best_valid_loss:
                        best_valid_loss = total_valid_loss_avg
                        validation_check = 0
                        torch.save(
                            self.model.state_dict(), self.output_dir / "best_model.pt"
                        )
                    else:
                        validation_check += 1
                        if validation_check >= self.config.validation_patience:
                            print("Early stopping triggered.")
                            return

                    # Save model
                    if epoch % self.config.save_every_n_epochs == 0:
                        torch.save(
                            self.model.state_dict(),
                            self.output_dir
                            / f"model_epoch_{epoch}_batch_{batch_num}.pt",
                        )


class ImagePool:
    """History of generated images for the discriminator, as in CycleGAN (pool of 50).

    Until the pool is full every fake is stored and returned. Afterwards each fake is, with
    probability 0.5, swapped for a randomly chosen older one (which it replaces in the pool),
    so D is trained on a mix of current and past generator outputs. Masks travel with their
    images so the brain-only adversarial loss still applies.
    """

    def __init__(self, size=50):
        self.size = size
        self.items = []

    def query(self, images, masks):
        if self.size == 0:
            return images, masks
        out_x, out_m = [], []
        for x, m in zip(images.detach(), masks):
            x, m = x[None], m[None]
            if len(self.items) < self.size:
                self.items.append((x.clone(), m.clone()))
                out_x.append(x)
                out_m.append(m)
            elif random.random() < 0.5:
                j = random.randrange(self.size)
                old_x, old_m = self.items[j]
                self.items[j] = (x.clone(), m.clone())
                out_x.append(old_x)
                out_m.append(old_m)
            else:
                out_x.append(x)
                out_m.append(m)
        return torch.cat(out_x), torch.cat(out_m)


class GANModel(SynthModel):
    config_class = GANConfig  # subclasses may use an extended config
    pool_size = 50  # CycleGAN image buffer
    adam_betas = (0.5, 0.999)  # CycleGAN / DCGAN Adam setting for GAN training

    def __init__(
        self, config_file_path, generator_weights=None, discriminator_weights=None
    ):
        self.config_file_path = config_file_path
        self.config = self.config_class.from_yaml(self.config_file_path)

        # Set up output directory
        self.run_name = (
            self.config.run_name + "_" if self.config.run_name is not None else ""
        )
        # resume: "" and None both mean "new run"
        self.resuming = bool(self.config.resume)
        if not self.resuming:
            self.name = f"{self.config.generator}_{self.run_name}{datetime.now().strftime('%Y-%m-%d_%H-%M-%S')}"
        else:
            self.name = f"{Path(self.config.resume).name}"
        self.output_dir = Path(self.config.output_dir) / self.name
        self.output_dir.mkdir(parents=True, exist_ok=True)

        if self.resuming:
            resume = Path(self.config.resume)
            generator_weights = generator_weights or resume / "best_generator.pt"
            discriminator_weights = (
                discriminator_weights or resume / "best_discriminator.pt"
            )

        # Create model and dataset/dataloaders
        self.generator = models[self.config.generator](self.config.generator_options)
        self.discriminator = models["patch_classifier"](
            self.config.discriminator_options
        )
        for net, path in [
            (self.generator, generator_weights),
            (self.discriminator, discriminator_weights),
        ]:
            if path is not None and Path(path).exists():
                net.load_state_dict(torch.load(path, map_location="cpu"))
            elif path is not None:
                print(
                    f"Warning: {path} not found; {type(net).__name__} starts from scratch."
                )

        self.device = torch.device(self.config.device)

        self.channel_names = ["T1", "T2", "PD"]
        self.pulse_sequence_type_names = ["MPRAGE", "SE", "GRE", "FLAIR"]
        self.losses = self.config.losses
        self.loss_weights = self.config.loss_weights
        self.reconstruct = self.config.reconstruct

    def synthesize_mri(self, outputs, acq_params, exists, masks):
        """Generate synthetic MRI from model outputs and acquisition parameters."""
        synth_outputs = torch.zeros(
            outputs.shape[0], outputs.shape[2], outputs.shape[3], device=outputs.device
        )
        for i in range(outputs.shape[0]):
            if exists[i]:
                acq_params_img = {k: v[i] for k, v in acq_params.items()}
                synthesized_image = synthesize_mri(
                    outputs[i, 0, :, :],
                    outputs[i, 1, :, :],
                    outputs[i, 2, :, :],
                    acq_params_img,
                )
                synthesized_image = synthesized_image * masks[i]
                synth_outputs[i] = synthesized_image.unsqueeze(0)
            else:
                synth_outputs[i] = torch.ones_like(outputs[i, 0, :, :])
        return synth_outputs

    def _normalize_like_dataset(self, tensor, mask):
        p = torch.quantile(tensor.flatten(1), 0.9999, dim=1).view(-1, 1, 1, 1)
        return (tensor / (p + 1e-5)).clamp(0.0, 5.0)

    def _encode_acq(self, acq):
        """acq: dict of [B] tensors from the dataloader -> [B, COND_CH, 1, 1]."""
        pst = acq["PulseSequenceType"].long().to(self.device)
        known = (pst >= 0).float().unsqueeze(1)
        onehot = (
            F.one_hot(pst.clamp(min=0), N_SEQ_TYPES).float() * known
        )  # unknown -> all zeros

        vals, flags = [], []
        for k in ACQ_CONT_KEYS:
            v = acq[k].float().to(self.device)
            present = v >= 0
            scaled = (
                torch.log10(v.clamp(min=1e-4)) / 2.0
                if k in LOG_KEYS
                else v / ACQ_SCALES[k]
            )
            vals.append(torch.where(present, scaled, torch.zeros_like(scaled)))
            flags.append(present.float())

        cond = torch.cat([onehot, torch.stack(vals, 1), torch.stack(flags, 1)], dim=1)
        return cond[:, :, None, None]

    def _adv_loss(self, logits, target, m):
        """Least-squares PatchGAN loss (as in CycleGAN), averaged only over patches that
        touch the brain.

        Background patches are 0 in real and fake alike, so averaging over them dilutes the
        loss and the gradient. m: [N, 1, H, W] brain mask.
        """
        pm = (F.adaptive_max_pool2d(m.float(), logits.shape[-2:]) > 0).float()
        l = (logits - float(target)) ** 2
        return (l * pm).sum() / pm.sum().clamp_min(1.0)

    def _pooled(self, name, images, masks, train_mode):
        """Fakes for the discriminator step: from the image pool during training."""
        if not train_mode:
            return images.detach(), masks
        if not hasattr(self, "_pools"):
            self._pools = {}
        pool = self._pools.setdefault(name, ImagePool(self.pool_size))
        return pool.query(images, masks)

    def _make_optimizer(self, module, lr):
        """Adam with CycleGAN's betas (0.5, 0.999); other optimizers as configured."""
        if self.config.optimizer == "adam":
            return torch.optim.Adam(module.parameters(), lr=lr, betas=self.adam_betas)
        return optimizers[self.config.optimizer](module, lr)

    # ------------------------------------------------------------ hooks
    # Subclasses (e.g. CycleGANModel) override these to add networks.

    def _networks(self):
        """Every trainable network, by checkpoint name."""
        return {"generator": self.generator, "discriminator": self.discriminator}

    def _build_optimizers(self):
        self.generator_optimizer = self._make_optimizer(
            self.generator, self.config.learning_rate
        )
        self.discriminator_optimizer = self._make_optimizer(
            self.discriminator, self.config.discriminator_learning_rate
        )

    def _paired(self, mode):
        """Hook: return two slices of the same session per item for this split."""
        return False

    def _wrap_dataset(self, dataset, mode):
        """Hook to wrap the train/valid datasets after they are built."""
        return dataset

    def _save_checkpoint(self, tag):
        """tag 'best' -> best_<name>.pt; otherwise <name>_<tag>.pt (same names as before)."""
        for name, net in self._networks().items():
            fname = f"best_{name}.pt" if tag == "best" else f"{name}_{tag}.pt"
            torch.save(net.state_dict(), self.output_dir / fname)

    # ------------------------------------------------------------ resume

    def _save_state(self, step, best_valid_loss):
        """Everything needed for an exact resume (weights, optimizers, counters, RNG, wandb id)."""
        torch.save(
            {
                "nets": {k: n.state_dict() for k, n in self._networks().items()},
                "opt_g": self.generator_optimizer.state_dict(),
                "opt_d": self.discriminator_optimizer.state_dict(),
                "step": step,
                "best_valid_loss": best_valid_loss,
                "wandb_id": wandb.run.id if wandb.run is not None else None,
                "rng": {
                    "torch": torch.get_rng_state(),
                    "cuda": torch.cuda.get_rng_state_all()
                    if torch.cuda.is_available()
                    else None,
                    "numpy": np.random.get_state(),
                    "python": random.getstate(),
                },
            },
            self.output_dir / "last.pt",
        )

    def _load_state(self):
        """Restore from <resume>/last.pt if it exists (runs saved by this version); else None."""
        path = Path(self.config.resume) / "last.pt"
        if not path.exists():
            return None
        ckpt = torch.load(path, map_location=self.device, weights_only=False)
        for k, n in self._networks().items():
            n.load_state_dict(ckpt["nets"][k])
        self.generator_optimizer.load_state_dict(ckpt["opt_g"])
        self.discriminator_optimizer.load_state_dict(ckpt["opt_d"])
        rng = ckpt["rng"]
        torch.set_rng_state(rng["torch"].cpu())
        if rng["cuda"] is not None and torch.cuda.is_available():
            torch.cuda.set_rng_state_all([s.cpu() for s in rng["cuda"]])
        np.random.set_state(rng["numpy"])
        random.setstate(rng["python"])
        print(f"Resumed full state from {path} (step {ckpt['step']}).")
        return ckpt

    def _find_wandb_id(self):
        """wandb run id of the run being resumed.

        Order: `wandb_id` in the config, then the newest <resume>/wandb/[offline-]run-<time>-<id>
        folder that wandb.init(dir=output_dir) created.
        """
        explicit = getattr(self.config, "wandb_id", None)
        if explicit:
            return explicit
        runs = [
            p
            for p in (Path(self.config.resume) / "wandb").glob("*run-*-*")
            if p.is_dir()
        ]
        if not runs:
            return None
        newest = max(runs, key=lambda p: p.name.split("run-", 1)[1])  # by timestamp
        return newest.name.rsplit("-", 1)[1]

    def _step_from_checkpoints(self, n_batches):
        """Fallback step: the latest generator_epoch_<e>_batch_<b>.pt in the resume folder."""
        best = -1
        for p in Path(self.config.resume).glob("generator_epoch_*_batch_*.pt"):
            m = re.fullmatch(r"generator_epoch_(\d+)_batch_(\d+)\.pt", p.name)
            if m:
                best = max(best, int(m[1]) * n_batches + int(m[2]))
        return best + 1 if best >= 0 else 0

    def _validate(self, valid_loader, quant_iter, step):
        """One pass over the validation set -> (mean recon loss, {name: mean value})."""
        sum_valid_loss = 0.0
        sum_valid_losses = defaultdict(float)
        with torch.no_grad():
            for valid_batch in tqdm(valid_loader, desc="Valid"):
                quant_batch = next(quant_iter)
                valid_total_loss, valid_loss_dict = self.run_batch(
                    valid_batch, quant_batch, step=step, mode="valid"
                )
                sum_valid_loss += valid_total_loss
                for k, v in valid_loss_dict.items():
                    sum_valid_losses[k] += v

                # Held-out synthesis: drop each contrast from the input in turn.
                # In fusion mode the held-out loss is reported as cross_recon_*.
                if self.config.generator in FUSION_GENERATORS:
                    for c, name in enumerate(self.config.contrasts):
                        _, ho = self.run_batch(
                            valid_batch,
                            quant_batch,
                            step=step,
                            mode="valid",
                            holdout_contrast=c,
                        )
                        sum_valid_losses[f"heldout_{name}"] += ho.get(
                            "cross_recon_l1", ho.get("cross_recon_mse", 0.0)
                        )
        n = len(valid_loader)
        return sum_valid_loss / n, {k: v / n for k, v in sum_valid_losses.items()}

    def train(self):
        """Main training and validation loop for the model."""

        # Seed random number generators for reproducibility
        torch.manual_seed(self.config.seed)
        torch.cuda.manual_seed(self.config.seed)
        random.seed(self.config.seed)
        np.random.seed(self.config.seed)

        self.model = self.generator
        self.adv_criterion = torch.nn.BCEWithLogitsLoss()

        self.quant_scales = torch.tensor(
            self.config.quant_scales, device=self.device
        ).view(1, -1, 1, 1)
        self.quant_units = torch.tensor(
            self.config.quant_units, device=self.device
        ).view(1, -1, 1, 1)

        # Set up datasets/dataloaders (sliced or volume, per config.dataset_type)
        train_dataset = make_dataset(self.config, "train", paired=self._paired("train"))
        valid_dataset = make_dataset(self.config, "valid", paired=self._paired("valid"))
        train_dataset = self._wrap_dataset(train_dataset, "train")
        valid_dataset = self._wrap_dataset(valid_dataset, "valid")
        quant_dataset = make_dataset(
            self.config,
            "train",
            dataset_path=self.config.quant_dataset_path,
            contrasts=self.config.quant_contrasts,
            normalization_method=None,
            with_params=False,
            dataset_type=self.config.quant_dataset_type or self.config.dataset_type,
        )

        train_loader = DataLoader(
            train_dataset,
            batch_size=self.config.batch_size,
            shuffle=True,
            num_workers=8,
        )
        valid_loader = DataLoader(
            valid_dataset,
            batch_size=self.config.batch_size,
            shuffle=False,
            num_workers=8,
        )
        quant_loader = DataLoader(
            quant_dataset,
            batch_size=self.config.batch_size,
            shuffle=True,
            num_workers=8,
        )

        # Set up losses and optimizer
        self.loss_functions = {
            loss_fn: loss_functions[loss_fn]() for loss_fn in self.config.losses
        }
        assert len(self.config.losses) == len(
            self.config.loss_weights
        ), "losses and loss_weights must have the same length"
        self.loss_weights = dict(
            zip(self.loss_functions.keys(), self.config.loss_weights)
        )
        if self.config.generator in FUSION_GENERATORS and not (
            {"cross_recon_l1", "cross_recon_mse"} & set(self.loss_functions)
        ):
            raise ValueError(
                "fusion generator: add 'cross_recon_l1' to losses, otherwise held-out "
                "contrasts produce no loss and training reduces to autoencoding"
            )
        self._build_optimizers()
        for net in self._networks().values():
            net.to(self.config.device)

        # ---- Resume: full state if last.pt exists, otherwise best_* weights (loaded in __init__)
        ckpt = self._load_state() if self.resuming else None
        wandb_id = None
        if self.resuming:
            wandb_id = (ckpt or {}).get("wandb_id") or self._find_wandb_id()
            if wandb_id is None:
                print("Warning: no wandb run id found; logging to a new wandb run.")

        # Initialize wandb (config set after init so a changed config can't block resuming)
        wandb.login()
        run = wandb.init(
            project=self.config.project_name,
            dir=str(self.output_dir),
            name=self.name,
            mode=self.config.wandb_mode,
            notes=self.config.notes,
            id=wandb_id,
            resume="allow" if wandb_id else None,
        )
        run.config.update(asdict(self.config), allow_val_change=True)
        print(
            f"Running with config {self.config_file_path} and output directory {self.output_dir}..."
        )

        # ---- Where to continue
        n_batches = len(train_loader)
        if ckpt is not None:
            step = ckpt["step"] + 1
        elif self.resuming:
            last = None
            if wandb_id:
                try:  # last logged step of the resumed wandb run
                    last = run.summary["_step"]
                except Exception:
                    last = None
            step = (
                int(last) + 1
                if last is not None
                else self._step_from_checkpoints(n_batches)
            )
        else:
            step = 0
        start_epoch, skip_batches = divmod(step, n_batches)
        if self.resuming and ckpt is None:
            # No saved RNG state: reseed from the step so the data order differs from epoch 0
            torch.manual_seed(self.config.seed + step)
            random.seed(self.config.seed + step)
            np.random.seed((self.config.seed + step) % 2**32)

        # Need to infinitely generator from quant_loader
        def infinite(loader):
            while True:
                yield from loader

        quant_iter = infinite(quant_loader)

        # ---- Best validation loss so far
        if ckpt is not None:
            best_valid_loss = ckpt["best_valid_loss"]
        elif self.resuming:
            # The loaded weights ARE the best checkpoint, so its validation loss is the record
            # to beat; without this the first validation would overwrite best_*.pt.
            best_valid_loss, _ = self._validate(valid_loader, quant_iter, step)
            print(f"Validation loss of resumed best weights: {best_valid_loss:.5f}")
        else:
            best_valid_loss = float("inf")
        validation_check = 0  # fresh patience after a resume

        # ---- LR warm-up when the optimizers start without their Adam moments
        warmup = (
            getattr(self.config, "resume_warmup_steps", 500)
            if (self.resuming and ckpt is None)
            else 0
        )
        base_lrs = [
            (opt, [g["lr"] for g in opt.param_groups])
            for opt in (self.generator_optimizer, self.discriminator_optimizer)
        ]

        def set_lr_scale(s):
            for opt, lrs in base_lrs:
                for g, lr in zip(opt.param_groups, lrs):
                    g["lr"] = lr * s

        if self.resuming:
            print(
                f"Resuming at step {step} (epoch {start_epoch}, batch {skip_batches}), "
                f"best valid loss {best_valid_loss:.5f}, LR warm-up {warmup} steps."
            )

        steps_done = 0
        for epoch in range(start_epoch, self.config.num_epochs):
            for batch_num, batch in enumerate(
                tqdm(
                    train_loader,
                    desc=f"Train (Epoch {epoch + 1}/{self.config.num_epochs})",
                )
            ):
                if epoch == start_epoch and batch_num < skip_batches:
                    continue  # already trained on this many batches of the epoch
                if steps_done < warmup:
                    set_lr_scale((steps_done + 1) / warmup)
                elif steps_done == warmup and warmup > 0:
                    set_lr_scale(1.0)
                steps_done += 1

                quant_batch = next(quant_iter)

                self.generator_optimizer.zero_grad()
                self.discriminator_optimizer.zero_grad()

                # Plot something every 100 batches
                intra_modality_plot_path = (
                    self.output_dir
                    / f"intra_modality_epoch_{epoch}_batch_{batch_num}.png"
                    if batch_num % 100 == 0
                    else None
                )
                cross_modality_plot_path = (
                    self.output_dir
                    / f"cross_modality_epoch_{epoch}_batch_{batch_num}.png"
                    if batch_num % 100 == 0
                    else None
                )

                self.run_batch(
                    batch,
                    quant_batch,
                    step=step,
                    mode="train",
                    intra_modality_plot_path=intra_modality_plot_path,
                    cross_modality_plot_path=cross_modality_plot_path,
                )

                if batch_num % 100 == 0:
                    wandb.log(
                        {
                            "train/intra_modality_examples": wandb.Image(
                                str(intra_modality_plot_path)
                            ),
                            "train/cross_modality_examples": wandb.Image(
                                str(cross_modality_plot_path)
                            ),
                        },
                        step=step,
                    )

                # Validation step
                if (batch_num + 1) % self.config.validate_every_n_batches == 0 or (
                    (batch_num + 1) == n_batches
                    and self.config.validate_every_n_batches > n_batches
                ):
                    total_valid_loss_avg, valid_avgs = self._validate(
                        valid_loader, quant_iter, step
                    )
                    wandb.log({"valid/recon_loss": total_valid_loss_avg}, step=step)
                    wandb.log(
                        {f"valid/{k}": v for k, v in valid_avgs.items()}, step=step
                    )

                    if total_valid_loss_avg < best_valid_loss:
                        best_valid_loss = total_valid_loss_avg
                        validation_check = 0
                        self._save_checkpoint("best")
                    else:
                        validation_check += 1

                    # Save model
                    if epoch % self.config.save_every_n_epochs == 0:
                        self._save_checkpoint(f"epoch_{epoch}_batch_{batch_num}")
                    self._save_state(step, best_valid_loss)

                    if validation_check >= self.config.validation_patience:
                        print("Early stopping triggered.")
                        return

                step += 1

    def _sample_cross_contrasts(self, batch, contrast_idx):
        """Pick a random *other* existing contrast per sample.

        Falls back to contrast_idx itself when no other contrast exists; _cross_targets
        then marks that sample as not existing, so it is excluded from the cross loss
        (the original version crashed in np.random.choice on an empty array).
        """
        available = torch.stack([b["exists"] for b in batch], dim=-1)  # [B, C]
        other_ids = []
        for row in available:
            cands = np.setdiff1d(np.where(row.cpu().numpy() == 1)[0], [contrast_idx])
            other_ids.append(
                int(np.random.choice(cands)) if len(cands) else contrast_idx
            )
        return other_ids

    def _synth_norm(self, maps, acq, exists, masks):
        """Physics synthesis followed by the dataset's intensity normalization -> [B, H, W]."""
        s = self.synthesize_mri(maps, acq, exists, masks)
        return self._normalize_like_dataset(s.unsqueeze(1), None).squeeze(1)

    def _cross_targets(self, batch, contrast_idx, maps, exists, acq_keys):
        """Synthesize a randomly chosen other contrast from `maps` and gather its target."""
        cross_ids = self._sample_cross_contrasts(batch, contrast_idx)
        cross_images = torch.stack(
            [batch[c]["image"][i] for i, c in enumerate(cross_ids)]
        ).to(self.device)
        cross_exists = torch.stack(
            [torch.as_tensor(batch[c]["exists"][i]) for i, c in enumerate(cross_ids)]
        )
        not_self = torch.tensor(
            [c != contrast_idx for c in cross_ids], dtype=cross_exists.dtype
        )
        cross_exists = (
            cross_exists * torch.as_tensor(exists) * not_self
        )  # source + target must exist
        cross_masks = torch.stack(
            [batch[c]["mask"][i] for i, c in enumerate(cross_ids)]
        ).to(self.device)
        cross_acq = {
            k: torch.stack([batch[c][k][i] for i, c in enumerate(cross_ids)])
            for k in acq_keys
        }

        cross_outputs = self._synth_norm(maps, cross_acq, cross_exists, cross_masks)

        for i, c in enumerate(cross_ids):
            if batch[c]["contrast_name"][i] not in self.reconstruct:
                cross_images[i] = torch.ones_like(cross_images[i])
                cross_outputs[i] = torch.ones_like(cross_outputs[i])

        return cross_ids, cross_images, cross_exists, cross_acq, cross_outputs

    def _fusion_inputs(self, batch, acq_keys):
        """Stack all contrasts for the fusion generator."""
        images_all = torch.cat([b["image"] for b in batch], dim=1).to(
            self.device
        )  # [B, C, H, W]
        exists_all = (
            torch.stack([torch.as_tensor(b["exists"]) for b in batch], dim=1)
            .bool()
            .to(self.device)
        )
        masks_all = torch.stack([b["mask"] for b in batch], dim=1).to(
            self.device
        )  # [B, C, 1, H, W]
        mask = (masks_all * exists_all[:, :, None, None, None]).amax(
            dim=1
        )  # union of present masks
        conditions = torch.stack(
            [self._encode_acq({k: b[k] for k in acq_keys}).flatten(1) for b in batch],
            dim=1,
        )  # [B, C, cond_ch]
        return images_all, exists_all, mask, conditions

    # ---------------------------------------------------------------- run_batch

    def run_batch(
        self,
        batch,
        quant_batch,
        step,
        mode="train",
        intra_modality_plot_path=None,
        cross_modality_plot_path=None,
        holdout_contrast=None,
    ):
        """One training/validation step.

        holdout_contrast: (fusion only) index of a contrast to remove from the *input* while
        keeping it as a reconstruction target, e.g. to log held-out synthesis during validation.

        Loss semantics
        --------------
        simple_unet: recon_l1 = same contrast as input; cross_recon_l1 = a different contrast
                     synthesized from the single-contrast maps (never seen by the network).
        fusion:      recon_l1 = contrasts that WERE in the input (autoencoding);
                     cross_recon_l1 = contrasts that were NOT in the input (held out by
                     holdout_one / dropout / holdout_contrast). During training every sample
                     with >= 2 contrasts has at least one held out.
        """
        train_mode = mode == "train"
        self.generator.train(train_mode)
        self.discriminator.train(train_mode)

        acq_keys = [k for k in ACQ_KEYS if k in batch[0]]
        fusion = self.config.generator in FUSION_GENERATORS
        do_cross = len(batch) > 1

        all_outputs, all_synth, all_cross_outputs, all_cross_images, all_cross_ids = (
            [],
            [],
            [],
            [],
            [],
        )
        all_images, all_exists, all_cross_exists, all_masks, all_recon_exists = (
            [],
            [],
            [],
            [],
            [],
        )
        all_acq_params, all_cross_acq_params = [], []

        # ---- Fusion generator: a single forward pass over all contrasts ----
        fake_maps = None
        if fusion:
            images_all, exists_all, mask, conditions = self._fusion_inputs(
                batch, acq_keys
            )
            input_exists = exists_all
            if train_mode:
                input_exists = holdout_one(
                    exists_all
                )  # guarantees >= 1 held-out target
                input_exists = drop_contrasts(
                    input_exists, self.config.contrast_dropout
                )
            if holdout_contrast is not None:
                input_exists = input_exists.clone()
                input_exists[:, holdout_contrast] = False
            maps = self.generator(
                images_all, mask, conditions, input_exists
            )  # [B, 3, H, W]
            fake_maps = maps[input_exists.any(dim=1)]  # each subject's maps once, for D

        # ---- Per contrast: (single-contrast forward), synthesis, cross targets ----
        for contrast_idx, b in enumerate(batch):
            images = b["image"].to(self.device)  # [B, 1, H, W]
            exists = b[
                "exists"
            ]  # ORIGINAL exists: dropped/held-out inputs are still targets
            masks = b["mask"].to(self.device)
            acq_params = {k: b[k] for k in acq_keys}

            if fusion:
                outputs = maps
            else:
                cond = self._encode_acq(acq_params)
                outputs = self.generator(images, masks, condition=cond) * masks

            synth_outputs = self._synth_norm(outputs, acq_params, exists, masks)

            if b["contrast_name"][0] not in self.reconstruct:
                synth_outputs = torch.ones_like(synth_outputs)
                images = torch.ones_like(images)  # target too, so the loss is truly 0

            ex = torch.as_tensor(exists).bool()
            if fusion:
                # Split this contrast's reconstruction by whether the network saw it as input.
                seen = input_exists[:, contrast_idx].cpu()
                recon_exists = (ex & seen).long()
                if do_cross:
                    all_cross_outputs.append(synth_outputs)
                    all_cross_images.append(images)
                    all_cross_exists.append((ex & ~seen).long())
                    all_cross_acq_params.append(acq_params)
                    all_cross_ids.append([contrast_idx] * images.shape[0])
            else:
                recon_exists = ex.long()
                if do_cross:
                    cross_ids, cross_images, cross_exists, cross_acq, cross_outputs = (
                        self._cross_targets(
                            batch, contrast_idx, outputs, exists, acq_keys
                        )
                    )
                    all_cross_outputs.append(cross_outputs)
                    all_cross_images.append(cross_images)
                    all_cross_exists.append(cross_exists)
                    all_cross_acq_params.append(cross_acq)
                    all_cross_ids.append(cross_ids)

            all_outputs.append(outputs)
            all_synth.append(synth_outputs)
            all_exists.append(ex.long())  # original availability (plots)
            all_recon_exists.append(recon_exists)  # what counts toward recon_l1
            all_images.append(images)
            all_masks.append(masks)
            all_acq_params.append(acq_params)

        # ---- Reconstruction losses ----
        cat_or_none = lambda xs: torch.cat(xs) if xs else None
        recon_loss, loss_dict = self._compute_losses(
            outputs=torch.cat(all_outputs),
            synth_outputs=torch.cat(all_synth),
            images=torch.cat(all_images),
            exists=torch.cat(all_recon_exists),
            cross_outputs=cat_or_none(all_cross_outputs),
            cross_images=cat_or_none(all_cross_images),
            cross_exists=cat_or_none(all_cross_exists),
        )

        # ---- Adversarial: discriminator step ----
        adv = self.loss_functions["adversarial"]
        adv_weight = self.loss_weights["adversarial"]

        # Convert quantized images to the correct units
        quant_images = torch.cat(
            [q["image"].to(self.device) for q in quant_batch], dim=1
        )  # raw units
        quant_images = quant_images * self.quant_units  # -> T1/T2 in s, PD as fraction
        q_mask = quant_batch[0]["mask"].to(self.device)
        real = quant_images * q_mask

        if fusion:
            fake = fake_maps
            fake_m = mask[input_exists.any(dim=1)]
        else:
            fake_exists = torch.cat(all_exists).bool().to(self.device)
            fake = torch.cat(all_outputs)[fake_exists]
            fake_m = torch.cat(all_masks)[fake_exists]
        has_fake = fake.shape[0] > 0

        zero = torch.tensor(0.0, device=self.device)
        d_loss = zero
        if has_fake:
            pool_fake, pool_m = self._pooled("y", fake, fake_m, train_mode)
            d_real = self.discriminator(real / self.quant_scales)
            d_fake = self.discriminator(pool_fake / self.quant_scales)
            d_loss = 0.5 * (
                self._adv_loss(d_real, 1, q_mask) + self._adv_loss(d_fake, 0, pool_m)
            )
            if train_mode:
                self.discriminator_optimizer.zero_grad()
                d_loss.backward()
                self.discriminator_optimizer.step()

        # ---- Backward cycle: q -> f(q, theta) -> G -> q ----
        cycle_loss = zero
        if "cycle" in self.loss_functions:
            n = min(
                real.shape[0], batch[0]["image"].shape[0]
            )  # last batches can differ in size
            q, qm = real[:n], q_mask[:n]

            if fusion:
                # Simulate every contrast from the same q with the acq params of a real subject,
                # then fuse them back: G(f(q, theta_1), ..., f(q, theta_C)) ~= q
                x_syn, conds, syn_exists = [], [], []
                for b in batch:
                    acq = {k: b[k][:n] for k in acq_keys}
                    ok = torch.as_tensor(b["exists"][:n]).bool()
                    if b["contrast_name"][0] not in self.reconstruct:
                        ok = torch.zeros_like(
                            ok
                        )  # physics model not trusted for this contrast
                    with torch.no_grad():
                        x_syn.append(self._synth_norm(q, acq, ok, qm))
                    conds.append(self._encode_acq(acq).flatten(1))
                    syn_exists.append(ok)
                x_syn = torch.stack(x_syn, dim=1)  # [n, C, H, W]
                conds = torch.stack(conds, dim=1)  # [n, C, cond_ch]
                syn_exists = torch.stack(syn_exists, dim=1).to(self.device)  # [n, C]
                if train_mode:
                    syn_exists = drop_contrasts(
                        syn_exists, self.config.contrast_dropout
                    )

                keep = syn_exists.any(dim=1)
                if keep.any():
                    q_hat = self.generator(
                        x_syn[keep], qm[keep], conds[keep], syn_exists[keep]
                    )
                    cycle_loss = self.loss_functions["cycle"](
                        q_hat / self.quant_scales, q[keep] / self.quant_scales
                    )
            else:
                n_terms = 0
                for b in batch:
                    if b["contrast_name"][0] not in self.reconstruct:
                        continue
                    valid = torch.as_tensor(
                        b["exists"][:n]
                    ).bool()  # only borrow real acq params
                    if valid.sum() == 0:
                        continue
                    vi = valid.nonzero(as_tuple=True)[0]
                    vi_d = vi.to(self.device)
                    q_v, m_v = q[vi_d], qm[vi_d]
                    acq = {k: b[k][:n][vi] for k in acq_keys}

                    with torch.no_grad():  # q is data; no grad needed through f
                        x_syn = self._synth_norm(
                            q_v, acq, torch.ones(len(vi)), m_v
                        ).unsqueeze(1)

                    q_hat = (
                        self.generator(x_syn, m_v, condition=self._encode_acq(acq))
                        * m_v
                    )
                    cycle_loss = cycle_loss + self.loss_functions["cycle"](
                        q_hat / self.quant_scales, q_v / self.quant_scales
                    )
                    n_terms += 1
                cycle_loss = cycle_loss / max(n_terms, 1)

        # ---- Generator step (fresh D forward after the D update) ----
        g_adv = zero
        if has_fake:
            d_fake_g = self.discriminator(fake / self.quant_scales)
            g_adv = self._adv_loss(d_fake_g, 1, fake_m)

        total_loss = (
            recon_loss
            + adv_weight * g_adv
            + self.loss_weights.get("cycle", 0.0) * cycle_loss
        )

        loss_dict["adversarial"] = g_adv.detach()
        loss_dict["d_loss"] = d_loss.detach()
        loss_dict["cycle"] = cycle_loss.detach()
        loss_dict["total"] = total_loss.detach()

        if train_mode:
            self.generator_optimizer.zero_grad()
            total_loss.backward()
            self.generator_optimizer.step()
            wandb.log({f"train/{k}": v.item() for k, v in loss_dict.items()}, step=step)

        # ---- Plots ----
        if not do_cross:
            cross_modality_plot_path = None
        if intra_modality_plot_path is not None or cross_modality_plot_path is not None:
            self._make_plots(
                batch=batch,
                batch_images=all_images,
                batch_outputs=all_outputs,
                batch_synth_outputs=all_synth,
                batch_exists=all_exists,
                batch_pulse_seq_types=[b["PulseSequenceType"] for b in batch],
                batch_cross_synth_outputs=all_cross_outputs or None,
                batch_cross_images=all_cross_images or None,
                batch_cross_pulse_seq_types=[
                    ca["PulseSequenceType"] for ca in all_cross_acq_params
                ],
                batch_cross_contrast_name=[
                    [batch[c]["contrast_name"][i] for i, c in enumerate(ids)]
                    for ids in all_cross_ids
                ],
                intra_modality_plot_path=intra_modality_plot_path,
                cross_modality_plot_path=cross_modality_plot_path,
            )

        return recon_loss.item(), {k: v.item() for k, v in loss_dict.items()}


class CycleGANModel(GANModel):
    """Full CycleGAN between weighted MRI (X) and quantitative maps (Y).

    G   : X -> Y  the fusion generator (subset of contrasts + theta_c -> T1/T2/PD)
    F   : Y -> X  a learned generator (maps + theta -> one weighted image), replacing the
                  fixed signal equation; optionally physics + learned residual
    D_Y : real vs. synthetic quantitative maps            (as in GANModel)
    D_X : real vs. synthetic weighted images, unconditional (no acquisition parameters)

    Losses (names as in config `losses`):
      recon_l1        X->Y->X on contrasts given to G      ||F(G(x_S), theta_c) - x_c||, c in S
      cross_recon_l1  X->Y->X on withheld contrasts        same, c not in S
      cycle           Y->X->Y                              ||G({F(y, theta_c), theta_c}) - y||
      adversarial     G vs D_Y
      adversarial_x   F vs D_X
      physics         optional: ||F(y, theta) - N(f_phys(y, theta))||, keeps F physical
    """

    config_class = CycleGANConfig

    def __init__(
        self,
        config_file_path,
        generator_weights=None,
        discriminator_weights=None,
        f_generator_weights=None,
        image_discriminator_weights=None,
    ):
        super().__init__(config_file_path, generator_weights, discriminator_weights)
        if self.config.generator not in FUSION_GENERATORS:
            raise ValueError(f"CycleGANModel expects generator in {FUSION_GENERATORS}")

        self.f_generator = models[self.config.f_generator](
            self.config.f_generator_options
        )
        # D_X is unconditional: it sees only the image (1 channel), never acquisition params
        self.image_discriminator = models["patch_classifier"](
            {**self.config.image_discriminator_options, "in_ch": 1}
        )
        if self.resuming:
            resume = Path(self.config.resume)
            f_generator_weights = f_generator_weights or resume / "best_f_generator.pt"
            image_discriminator_weights = (
                image_discriminator_weights or resume / "best_image_discriminator.pt"
            )
        for net, path in [
            (self.f_generator, f_generator_weights),
            (self.image_discriminator, image_discriminator_weights),
        ]:
            if path is not None and Path(path).exists():
                net.load_state_dict(torch.load(path, map_location="cpu"))

    # ------------------------------------------------------------ hooks

    def _networks(self):
        return {
            **super()._networks(),
            "f_generator": self.f_generator,
            "image_discriminator": self.image_discriminator,
        }

    def _build_optimizers(self):
        # One optimizer for both generators and one for both discriminators (as in CycleGAN)
        opt = self._make_optimizer
        self.generator_optimizer = opt(
            nn.ModuleList([self.generator, self.f_generator]), self.config.learning_rate
        )
        self.discriminator_optimizer = opt(
            nn.ModuleList([self.discriminator, self.image_discriminator]),
            self.config.discriminator_learning_rate,
        )

    # ------------------------------------------------------------ helpers

    def _apply_F(self, maps, acq, exists, masks):
        """Learned F: maps [B, 3, H, W] + acquisition -> normalized image [B, H, W]."""
        cond = self._encode_acq(acq)  # [B, cond_ch, 1, 1]
        img = self.f_generator(maps / self.quant_scales, masks, condition=cond)[:, 0]
        img = img * masks[:, 0]
        if self.config.f_physics_residual:
            img = img + self._synth_norm(maps, acq, exists, masks)
        return img

    def _d_x(self, images, cond=None):
        """Unconditional image discriminator: image [N, H, W] only."""
        return self.image_discriminator(images[:, None])

    # ---------------------------------------------------------- run_batch

    def run_batch(
        self,
        batch,
        quant_batch,
        step,
        mode="train",
        intra_modality_plot_path=None,
        cross_modality_plot_path=None,
        holdout_contrast=None,
    ):
        train_mode = mode == "train"
        for net in self._networks().values():
            net.train(train_mode)

        acq_keys = [k for k in ACQ_KEYS if k in batch[0]]
        do_cross = len(batch) > 1
        zero = torch.tensor(0.0, device=self.device)
        weight = lambda name: self.loss_weights.get(name, 0.0)

        all_outputs, all_synth, all_cross_outputs, all_cross_images, all_cross_ids = (
            [],
            [],
            [],
            [],
            [],
        )
        all_images, all_exists, all_cross_exists, all_recon_exists = [], [], [], []
        all_cross_acq_params = []

        # ================= X -> Y -> X =================
        images_all, exists_all, mask, conditions = self._fusion_inputs(batch, acq_keys)
        input_exists = exists_all
        if train_mode:
            input_exists = holdout_one(exists_all)  # >= 1 withheld target per sample
            input_exists = drop_contrasts(input_exists, self.config.contrast_dropout)
        if holdout_contrast is not None:
            input_exists = input_exists.clone()
            input_exists[:, holdout_contrast] = False
        y_hat = self.generator(
            images_all, mask, conditions, input_exists
        )  # [B, 3, H, W]

        for contrast_idx, b in enumerate(batch):
            images = b["image"].to(self.device)
            exists = b[
                "exists"
            ]  # original availability: withheld inputs are still targets
            masks = b["mask"].to(self.device)
            acq_params = {k: b[k] for k in acq_keys}

            x_hat = self._apply_F(y_hat, acq_params, exists, masks)  # [B, H, W]
            if b["contrast_name"][0] not in self.reconstruct:
                x_hat = torch.ones_like(x_hat)
                images = torch.ones_like(images)

            ex = torch.as_tensor(exists).bool()
            seen = input_exists[:, contrast_idx].cpu()
            all_recon_exists.append((ex & seen).long())
            if do_cross:
                all_cross_outputs.append(x_hat)
                all_cross_images.append(images)
                all_cross_exists.append((ex & ~seen).long())
                all_cross_acq_params.append(acq_params)
                all_cross_ids.append([contrast_idx] * images.shape[0])
            all_outputs.append(y_hat)
            all_synth.append(x_hat)
            all_exists.append(ex.long())
            all_images.append(images)

        cat_or_none = lambda xs: torch.cat(xs) if xs else None
        recon_loss, loss_dict = self._compute_losses(
            outputs=torch.cat(all_outputs),
            synth_outputs=torch.cat(all_synth),
            images=torch.cat(all_images),
            exists=torch.cat(all_recon_exists),
            cross_outputs=cat_or_none(all_cross_outputs),
            cross_images=cat_or_none(all_cross_images),
            cross_exists=cat_or_none(all_cross_exists),
        )

        # ================= Y -> X (fakes for D_X, inputs for the Y cycle) =================
        quant_images = torch.cat(
            [q["image"].to(self.device) for q in quant_batch], dim=1
        )
        q_mask = quant_batch[0]["mask"].to(self.device)
        real_y = quant_images * self.quant_units * q_mask  # T1/T2 in s, PD fraction

        n = min(real_y.shape[0], batch[0]["image"].shape[0])
        y, ym = real_y[:n], q_mask[:n]
        x_tilde, conds, syn_exists, phys = [], [], [], []
        real_x, real_x_m = [], []
        for b in batch:
            usable = b["contrast_name"][0] in self.reconstruct
            # acquisitions borrowed from real subjects (rows where that contrast exists)
            acq = {k: b[k][:n] for k in acq_keys}
            ok = torch.as_tensor(b["exists"][:n]).bool() & usable
            x_tilde.append(self._apply_F(y, acq, ok, ym))  # with grad: F is trained
            conds.append(self._encode_acq(acq))  # [n, cond_ch, 1, 1]
            syn_exists.append(ok.to(self.device))
            if "physics" in self.loss_functions:
                with torch.no_grad():
                    phys.append(self._synth_norm(y, acq, ok, ym))
            # real images of this contrast for D_X (whole batch)
            ex_full = (torch.as_tensor(b["exists"]).bool() & usable).to(self.device)
            real_x.append(b["image"].to(self.device)[:, 0][ex_full])
            real_x_m.append(b["mask"].to(self.device)[ex_full])

        syn_exists = torch.stack(syn_exists, dim=1)  # [n, C]
        fake_x = torch.cat([x_tilde[c][syn_exists[:, c]] for c in range(len(batch))])
        fake_x_m = torch.cat([ym[syn_exists[:, c]] for c in range(len(batch))])
        real_x, real_x_m = torch.cat(real_x), torch.cat(real_x_m)
        fake_y = y_hat[input_exists.any(dim=1)]
        fake_y_m = mask[input_exists.any(dim=1)]

        # ================= Discriminator step (unconditional D_Y and D_X) =================
        use_d_x = "adversarial_x" in self.loss_functions
        d_y_loss = d_x_loss = zero
        if fake_y.shape[0] > 0:
            pool_y, pool_y_m = self._pooled("y", fake_y, fake_y_m, train_mode)
            dr = self.discriminator(real_y / self.quant_scales)
            df = self.discriminator(pool_y / self.quant_scales)
            d_y_loss = 0.5 * (
                self._adv_loss(dr, 1, q_mask) + self._adv_loss(df, 0, pool_y_m)
            )

        if use_d_x and fake_x.shape[0] > 0 and real_x.shape[0] > 0:
            pool_x, pool_x_m = self._pooled("x", fake_x, fake_x_m, train_mode)
            dr = self._d_x(real_x)
            df = self._d_x(pool_x)
            d_x_loss = 0.5 * (
                self._adv_loss(dr, 1, real_x_m) + self._adv_loss(df, 0, pool_x_m)
            )
        if train_mode and (fake_y.shape[0] > 0 or fake_x.shape[0] > 0):
            self.discriminator_optimizer.zero_grad()
            (d_y_loss + d_x_loss).backward()
            self.discriminator_optimizer.step()

        # ================= Y -> X -> Y cycle =================
        cycle_loss = zero
        if "cycle" in self.loss_functions:
            x_tilde_all = torch.stack(x_tilde, dim=1)  # [n, C, H, W]
            conds_all = torch.stack(
                [c.flatten(1) for c in conds], dim=1
            )  # [n, C, cond_ch]
            cyc_exists = syn_exists
            if train_mode:
                cyc_exists = drop_contrasts(syn_exists, self.config.contrast_dropout)
            keep = cyc_exists.any(dim=1)
            if keep.any():
                y_rec = self.generator(
                    x_tilde_all[keep], ym[keep], conds_all[keep], cyc_exists[keep]
                )
                cycle_loss = self.loss_functions["cycle"](
                    y_rec / self.quant_scales, y[keep] / self.quant_scales
                )

        # ================= Optional physics prior on F =================
        physics_loss = zero
        if phys and fake_x.shape[0] > 0:
            phys_x = torch.cat([phys[c][syn_exists[:, c]] for c in range(len(batch))])
            physics_loss = self.loss_functions["physics"](fake_x, phys_x)

        # ================= Generator step (G and F) =================
        g_adv = f_adv = zero
        if fake_y.shape[0] > 0:
            d = self.discriminator(fake_y / self.quant_scales)
            g_adv = self._adv_loss(d, 1, fake_y_m)
        if use_d_x and fake_x.shape[0] > 0:
            d = self._d_x(fake_x)
            f_adv = self._adv_loss(d, 1, fake_x_m)

        total_loss = (
            recon_loss
            + weight("adversarial") * g_adv
            + weight("adversarial_x") * f_adv
            + weight("cycle") * cycle_loss
            + weight("physics") * physics_loss
        )

        loss_dict.update(
            adversarial=g_adv.detach(),
            adversarial_x=f_adv.detach(),
            d_loss=d_y_loss.detach(),
            d_x_loss=d_x_loss.detach(),
            cycle=cycle_loss.detach(),
            physics=physics_loss.detach(),
            total=total_loss.detach(),
        )

        if train_mode:
            self.generator_optimizer.zero_grad()
            total_loss.backward()
            self.generator_optimizer.step()
            wandb.log({f"train/{k}": v.item() for k, v in loss_dict.items()}, step=step)

        # ================= Plots =================
        if not do_cross:
            cross_modality_plot_path = None
        if intra_modality_plot_path is not None or cross_modality_plot_path is not None:
            self._make_plots(
                batch=batch,
                batch_images=all_images,
                batch_outputs=all_outputs,
                batch_synth_outputs=all_synth,
                batch_exists=all_exists,
                batch_pulse_seq_types=[b["PulseSequenceType"] for b in batch],
                batch_cross_synth_outputs=all_cross_outputs or None,
                batch_cross_images=all_cross_images or None,
                batch_cross_pulse_seq_types=[
                    ca["PulseSequenceType"] for ca in all_cross_acq_params
                ],
                batch_cross_contrast_name=[
                    [batch[c]["contrast_name"][i] for i, c in enumerate(ids)]
                    for ids in all_cross_ids
                ],
                intra_modality_plot_path=intra_modality_plot_path,
                cross_modality_plot_path=cross_modality_plot_path,
            )

        return recon_loss.item(), {k: v.item() for k, v in loss_dict.items()}


class ThetaCycleGANModel(CycleGANModel):
    """CycleGAN between weighted MRI (X) and quantitative maps (Y) with a learned contrast code.

    E_θ : x_c -> θ_c ∈ R^d               contrast code from the image (no metadata)
    G   : {x_c, θ_c}_{c∈S} -> ŷ          fusion generator, FiLM-conditioned on θ
    F   : (y, θ) -> x                    FiLM-UNet conditioned on θ
    D_Y : maps,   unconditional
    D_X : images, unconditional

    Losses (config names):
      recon_l1, cross_recon_l1   F(G(x_S), θ_c) vs x_c for c in S / c withheld
      cycle                      G({F(y, θ_c), E_θ(F(y, θ_c))}) vs y  (θ_c from another subject)
      adversarial, adversarial_x G vs D_Y, F vs D_X
      theta_nce                  contrastive θ: same contrast across slices vs other contrasts
      theta_cycle                E_θ(F(y, θ_c)) vs θ_c: synthesized images carry their θ
    """

    config_class = ThetaCycleGANConfig

    def __init__(
        self,
        config_file_path,
        generator_weights=None,
        discriminator_weights=None,
        f_generator_weights=None,
        image_discriminator_weights=None,
        theta_encoder_weights=None,
    ):
        super().__init__(
            config_file_path,
            generator_weights,
            discriminator_weights,
            f_generator_weights,
            image_discriminator_weights,
        )
        self.theta_encoder = ThetaEncoder(
            theta_dim=self.config.theta_dim, **self.config.theta_encoder_options
        )
        if self.resuming:
            theta_encoder_weights = (
                theta_encoder_weights
                or Path(self.config.resume) / "best_theta_encoder.pt"
            )
        if theta_encoder_weights is not None and Path(theta_encoder_weights).exists():
            self.theta_encoder.load_state_dict(
                torch.load(theta_encoder_weights, map_location="cpu")
            )

    # ------------------------------------------------------------ hooks

    def _networks(self):
        return {**super()._networks(), "theta_encoder": self.theta_encoder}

    def _build_optimizers(self):
        opt = self._make_optimizer
        self.generator_optimizer = opt(
            nn.ModuleList([self.generator, self.f_generator, self.theta_encoder]),
            self.config.learning_rate,
        )
        self.discriminator_optimizer = opt(
            nn.ModuleList([self.discriminator, self.image_discriminator]),
            self.config.discriminator_learning_rate,
        )

    def _paired(self, mode):
        # sliced -> PairedSliceDataset; volume -> two slices per volume load (make_dataset)
        return (
            mode == "train"
            and self.config.paired_slices
            and "theta_nce" in self.config.losses
        )

    # ------------------------------------------------------------ helpers

    def _thetas(self, batch):
        """θ for every contrast of a batch -> [B, C, d]."""
        return torch.stack(
            [
                self.theta_encoder(
                    b["image"].to(self.device), b["mask"].to(self.device)
                )
                for b in batch
            ],
            dim=1,
        )

    def _decode(self, maps, theta, masks):
        """F: maps [B, 3, H, W] + θ [B, d] -> image [B, H, W]."""
        img = self.f_generator(
            maps / self.quant_scales, masks, condition=theta[:, :, None, None]
        )[:, 0]
        return img * masks[:, 0]

    def _d_x(self, images, cond=None):
        """Unconditional image discriminator."""
        return self.image_discriminator(images[:, None])

    # ---------------------------------------------------------- run_batch

    def run_batch(
        self,
        batch,
        quant_batch,
        step,
        mode="train",
        intra_modality_plot_path=None,
        cross_modality_plot_path=None,
        holdout_contrast=None,
    ):
        # Paired datasets (PairedSliceDataset, or VolumeSliceDataset with slices_per_item=2)
        # yield (slice A, slice B); plain datasets yield slice A only
        pair = None
        if len(batch) == 2 and isinstance(batch[0], (list, tuple)):
            batch, pair = batch

        train_mode = mode == "train"
        for net in self._networks().values():
            net.train(train_mode)

        dev = self.device
        do_cross = len(batch) > 1
        zero = torch.tensor(0.0, device=dev)
        weight = lambda name: self.loss_weights.get(name, 0.0)

        all_outputs, all_synth, all_cross_outputs, all_cross_images, all_cross_ids = (
            [],
            [],
            [],
            [],
            [],
        )
        all_images, all_exists, all_cross_exists, all_recon_exists = [], [], [], []
        all_cross_acq_params = []

        # ================= X -> Y -> X =================
        images_all = torch.cat([b["image"] for b in batch], dim=1).to(
            dev
        )  # [B, C, H, W]
        exists_all = (
            torch.stack([torch.as_tensor(b["exists"]) for b in batch], 1).bool().to(dev)
        )
        masks_all = torch.stack([b["mask"] for b in batch], dim=1).to(
            dev
        )  # [B, C, 1, H, W]
        mask = (masks_all * exists_all[:, :, None, None, None]).amax(dim=1)
        theta = self._thetas(batch)  # [B, C, d]

        input_exists = exists_all
        if train_mode:
            input_exists = drop_contrasts(
                holdout_one(exists_all), self.config.contrast_dropout
            )
        if holdout_contrast is not None:
            input_exists = input_exists.clone()
            input_exists[:, holdout_contrast] = False
        y_hat = self.generator(images_all, mask, theta, input_exists)  # [B, 3, H, W]

        for c, b in enumerate(batch):
            images = b["image"].to(dev)
            exists = b["exists"]
            masks = b["mask"].to(dev)
            # θ_c comes from x_c itself, also when x_c was withheld from G (as in HACA3)
            x_hat = self._decode(y_hat, theta[:, c], masks)
            if b["contrast_name"][0] not in self.reconstruct:
                x_hat = torch.ones_like(x_hat)
                images = torch.ones_like(images)

            ex = torch.as_tensor(exists).bool()
            seen = input_exists[:, c].cpu()
            all_recon_exists.append((ex & seen).long())
            if do_cross:
                all_cross_outputs.append(x_hat)
                all_cross_images.append(images)
                all_cross_exists.append((ex & ~seen).long())
                all_cross_acq_params.append(
                    {"PulseSequenceType": b["PulseSequenceType"]}
                )
                all_cross_ids.append([c] * images.shape[0])
            all_outputs.append(y_hat)
            all_synth.append(x_hat)
            all_exists.append(ex.long())
            all_images.append(images)

        cat_or_none = lambda xs: torch.cat(xs) if xs else None
        recon_loss, loss_dict = self._compute_losses(
            outputs=torch.cat(all_outputs),
            synth_outputs=torch.cat(all_synth),
            images=torch.cat(all_images),
            exists=torch.cat(all_recon_exists),
            cross_outputs=cat_or_none(all_cross_outputs),
            cross_images=cat_or_none(all_cross_images),
            cross_exists=cat_or_none(all_cross_exists),
        )

        # ================= Y -> X: real maps decoded with θ of other subjects =================
        quant_images = torch.cat([q["image"].to(dev) for q in quant_batch], dim=1)
        q_mask = quant_batch[0]["mask"].to(dev)
        real_y = quant_images * self.quant_units * q_mask

        n = min(real_y.shape[0], images_all.shape[0])
        y, ym = real_y[:n], q_mask[:n]
        x_tilde, syn_exists, real_x, real_x_m = [], [], [], []
        for c, b in enumerate(batch):
            usable = b["contrast_name"][0] in self.reconstruct
            ok = torch.as_tensor(b["exists"][:n]).bool().to(dev) & usable
            x_tilde.append(self._decode(y, theta[:n, c], ym))  # [n, H, W]
            syn_exists.append(ok)
            ex_full = (torch.as_tensor(b["exists"]).bool() & usable).to(dev)
            real_x.append(b["image"].to(dev)[:, 0][ex_full])
            real_x_m.append(b["mask"].to(dev)[ex_full])
        syn_exists = torch.stack(syn_exists, dim=1)  # [n, C]
        fake_x = torch.cat([x_tilde[c][syn_exists[:, c]] for c in range(len(batch))])
        fake_x_m = torch.cat([ym[syn_exists[:, c]] for c in range(len(batch))])
        real_x, real_x_m = torch.cat(real_x), torch.cat(real_x_m)
        fake_y = y_hat[input_exists.any(dim=1)]
        fake_y_m = mask[input_exists.any(dim=1)]

        # ================= Discriminator step (unconditional D_Y and D_X) =================
        use_d_x = "adversarial_x" in self.loss_functions
        d_y_loss = d_x_loss = zero
        if fake_y.shape[0] > 0:
            pool_y, pool_y_m = self._pooled("y", fake_y, fake_y_m, train_mode)
            dr = self.discriminator(real_y / self.quant_scales)
            df = self.discriminator(pool_y / self.quant_scales)
            d_y_loss = 0.5 * (
                self._adv_loss(dr, 1, q_mask) + self._adv_loss(df, 0, pool_y_m)
            )

        if use_d_x and fake_x.shape[0] > 0 and real_x.shape[0] > 0:
            pool_x, pool_x_m = self._pooled("x", fake_x, fake_x_m, train_mode)
            dr = self._d_x(real_x)
            df = self._d_x(pool_x)
            d_x_loss = 0.5 * (
                self._adv_loss(dr, 1, real_x_m) + self._adv_loss(df, 0, pool_x_m)
            )
        if train_mode and (fake_y.shape[0] > 0 or fake_x.shape[0] > 0):
            self.discriminator_optimizer.zero_grad()
            (d_y_loss + d_x_loss).backward()
            self.discriminator_optimizer.step()

        # ================= Y -> X -> Y cycle, θ re-encoded from synthesized images ==========
        cycle_loss = theta_cycle_loss = zero
        need_tilde = (
            "cycle" in self.loss_functions or "theta_cycle" in self.loss_functions
        )
        if need_tilde:
            x_tilde_all = torch.stack(x_tilde, dim=1)  # [n, C, H, W]
            theta_tilde = torch.stack(
                [
                    self.theta_encoder(x_tilde[c][:, None], ym)
                    for c in range(len(batch))
                ],
                dim=1,
            )  # [n, C, d]
            if "theta_cycle" in self.loss_functions and syn_exists.any():
                theta_cycle_loss = self.loss_functions["theta_cycle"](
                    theta_tilde[syn_exists], theta[:n][syn_exists].detach()
                )
            if "cycle" in self.loss_functions:
                cyc_exists = syn_exists
                if train_mode:
                    cyc_exists = drop_contrasts(
                        syn_exists, self.config.contrast_dropout
                    )
                keep = cyc_exists.any(dim=1)
                if keep.any():
                    y_rec = self.generator(
                        x_tilde_all[keep], ym[keep], theta_tilde[keep], cyc_exists[keep]
                    )
                    cycle_loss = self.loss_functions["cycle"](
                        y_rec / self.quant_scales, y[keep] / self.quant_scales
                    )

        # ================= Contrastive θ across two slices of the same session ============
        nce_loss = zero
        if pair is not None and "theta_nce" in self.loss_functions:
            theta_b = self._thetas(pair)
            exists_b = (
                torch.stack([torch.as_tensor(b["exists"]) for b in pair], 1)
                .bool()
                .to(dev)
            )
            usable = torch.tensor(
                [b["contrast_name"][0] in self.reconstruct for b in batch], device=dev
            )[None, :]
            valid = exists_all & exists_b & usable
            nce_loss = self.loss_functions["theta_nce"](theta, theta_b, valid)

        # ================= Generator step (G, F, E_θ) =================
        g_adv = f_adv = zero
        if fake_y.shape[0] > 0:
            d = self.discriminator(fake_y / self.quant_scales)
            g_adv = self._adv_loss(d, 1, fake_y_m)
        if use_d_x and fake_x.shape[0] > 0:
            d = self._d_x(fake_x)
            f_adv = self._adv_loss(d, 1, fake_x_m)

        total_loss = (
            recon_loss
            + weight("adversarial") * g_adv
            + weight("adversarial_x") * f_adv
            + weight("cycle") * cycle_loss
            + weight("theta_nce") * nce_loss
            + weight("theta_cycle") * theta_cycle_loss
        )

        loss_dict.update(
            adversarial=g_adv.detach(),
            adversarial_x=f_adv.detach(),
            d_loss=d_y_loss.detach(),
            d_x_loss=d_x_loss.detach(),
            cycle=cycle_loss.detach(),
            theta_nce=nce_loss.detach(),
            theta_cycle=theta_cycle_loss.detach(),
            total=total_loss.detach(),
        )

        if train_mode:
            self.generator_optimizer.zero_grad()
            total_loss.backward()
            self.generator_optimizer.step()
            wandb.log({f"train/{k}": v.item() for k, v in loss_dict.items()}, step=step)

        # ================= Plots =================
        if not do_cross:
            cross_modality_plot_path = None
        if intra_modality_plot_path is not None or cross_modality_plot_path is not None:
            self._make_plots(
                batch=batch,
                batch_images=all_images,
                batch_outputs=all_outputs,
                batch_synth_outputs=all_synth,
                batch_exists=all_exists,
                batch_pulse_seq_types=[b["PulseSequenceType"] for b in batch],
                batch_cross_synth_outputs=all_cross_outputs or None,
                batch_cross_images=all_cross_images or None,
                batch_cross_pulse_seq_types=[
                    ca["PulseSequenceType"] for ca in all_cross_acq_params
                ],
                batch_cross_contrast_name=[
                    [batch[c]["contrast_name"][i] for i, c in enumerate(ids)]
                    for ids in all_cross_ids
                ],
                intra_modality_plot_path=intra_modality_plot_path,
                cross_modality_plot_path=cross_modality_plot_path,
            )

        return recon_loss.item(), {k: v.item() for k, v in loss_dict.items()}
