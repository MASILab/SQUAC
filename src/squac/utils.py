import torch
import torch.nn.functional as F
import numpy as np
import matplotlib.pyplot as plt
import random
import matplotlib.colors as colors
from importlib.resources import files

# Get lipari.csv and navia.csv
lipari_path = files("squac").joinpath("lipari.txt")
navia_path = files("squac").joinpath("navia.txt")


def remap_cmap_to_log(cmap, lower_level, upper_level):
    """Remap a linear colormap to a "log-like" colormap for perceptual uniformity of log data.
    See https://doi.org/10.1002/mrm.30290.

    Parameters
    ----------
    cmap : Matplotlib colormap
        Original colormap, should be perceptually uniform with respect to linear data.
    lower_level : float
        Lower bound of colormap.
    upper_level : float
        Upper bound of colormap.
    """
    # Check that bounds make sense
    assert upper_level > 0, "Upper bound must be positive."
    assert upper_level > lower_level, "Upper bound must be greater than lower bound."

    # Get colortable from cmap
    colortable = cmap(np.linspace(0, 1, 256))
    map_length = colortable.shape[0]

    # Remap
    e_inv = np.exp(-1.0)
    a_val = e_inv * upper_level
    m_val = np.max([a_val, lower_level])
    b_val = (1 / map_length) + (a_val >= lower_level) * (
        (a_val - lower_level) / (2 * a_val - lower_level)
    )
    b_val = b_val + 1e-7
    log_colortable = np.zeros_like(colortable)
    log_colortable[0, :] = colortable[0, :]

    log_portion = 1.0 / (np.log(m_val) - np.log(upper_level))

    for g in range(1, map_length):
        f = 0.0
        x = g * (upper_level - lower_level) / map_length + lower_level

        if x > m_val:
            # Log part of curve
            f = map_length * (
                (np.log(m_val) - np.log(x)) * log_portion * (1 - b_val) + b_val
            )
        else:
            if (lower_level < a_val) and (x > lower_level):
                f = (
                    map_length
                    * (
                        (x - lower_level)
                        / (a_val - lower_level)
                        * (b_val - (1.0 / map_length))
                    )
                    + 1.0
                )

            if x <= lower_level:
                f = 0.0

        log_colortable[g, :] = colortable[
            int(np.min([map_length, 1 + np.floor(f)])) - 1, :
        ]

    log_cmap = colors.ListedColormap(log_colortable)
    return log_cmap


def generate_quant_cmap(maptype, img, lower_level, upper_level):
    """Generate a colormap for quantitative relaxometry images.
    See https://doi.org/10.1002/mrm.30290.

    Parameters
    ----------
    maptype : str
        Type of relaxometry map to generate. Can be T1, T2, R1, or R2.
    img : Numpy array
        Image data to generate colormap for.
    lower_level : float
        Lower bound for colormap.
    upper_level : float
        Upper bound for colormap.

    Returns
    -------
    img_clipped : Numpy array
        Image data clipped to lower bound and upper bound, while setting NaN to black.
    cmap : Matplotlib colormap
        Colormap for the image data.
    """
    # If maptype is T1 or R1, use lipari
    if maptype.lower() == "t1" or maptype.lower() == "r1":
        colortable = np.loadtxt(lipari_path, delimiter=" ")
    # If maptype is T2 or R2, use navia
    elif maptype.lower() == "t2" or maptype.lower() == "r2":
        colortable = np.loadtxt(navia_path, delimiter=" ")

    # If R1 or R2, invert colormap
    if maptype.lower() == "r1" or maptype.lower() == "r2":
        colortable = colortable[::-1]

    # Add invalid color as black
    colortable = np.vstack(([0, 0, 0], colortable))

    # Clip image to bounds while setting NaN to black
    eps = (upper_level - lower_level) / colortable.shape[0]
    if lower_level < 0:
        img_clipped = (img < eps) * (lower_level - eps) + (img >= eps) * img
    else:
        img_clipped = (img < eps) * (lower_level - eps) + (img >= eps) * (
            (img < lower_level + eps) * (lower_level + 1.5 * eps)
            + (img >= lower_level + eps) * img
        )

    # Generate colormap
    linear_cmap = colors.ListedColormap(colortable)

    # Remap to log-like colormap
    cmap = remap_cmap_to_log(linear_cmap, lower_level, upper_level)

    return img_clipped, cmap


def calculate_features_for_contrastive_loss(
    patchifier, betas, source_images, available_contrast_id
):
    """
    Prepares query, positive, and negative examples for calculating contrastive loss.

    Args:
        betas (list of torch.Tensor): List of tensors of shape (batch_size, self.beta_dim, 224, 224),
            one for each contrast.
        source_images (list of torch.Tensor): List of tensors of shape (batch_size, 1, 224, 224),
            one for each contrast.
        available_contrast_id (torch.Tensor): Tensor of shape (batch_size, num_contrasts).
            Indicates which contrasts are available (1 if available, 0 if unavailable).

    Returns:
        query_features (torch.Tensor): Tensor of shape (batch_size, 128, num_query_patches=49).
            Also called anchor features. The feature dimension (128) and number of patches (49)
            are determined by self.patchifier.
        positive_features (torch.Tensor): Tensor of shape (batch_size, 128, num_positive_patches=49).
            Positive features are encouraged to be as close to query features as possible.
            The number of positive patches equals the number of query patches.
        negative_features (torch.Tensor): Tensor of shape (batch_size, 128, num_negative_patches).
            Negative features serve as negative examples and are pushed away from query features during training.
            The number of negative patches does not necessarily equal the number of query or positive patches.
    """
    batch_size = betas[0].shape[0]
    beta_dim = betas[0].shape[1]
    betas_stack = torch.stack(betas, dim=-1)
    source_images_stack = torch.stack(source_images, dim=-1)
    query_contrast_ids, positive_contrast_ids = [], []
    for subject_id in range(batch_size):
        try:
            contrast_id_tmp = random.sample(
                sorted(
                    set(available_contrast_id[subject_id].nonzero(as_tuple=True)[0])
                ),
                2,
            )
        except ValueError:
            print(f"Subject ID: {subject_id}")
            print(
                f"Available contrast ID: {available_contrast_id[subject_id].nonzero(as_tuple=True)[0]}"
            )
            if len(available_contrast_id[subject_id].nonzero(as_tuple=True)[0]) < 2:
                print("Available contrast ID is less than 2.")
            raise ValueError
        query_contrast_ids.append(contrast_id_tmp[0])
        positive_contrast_ids.append(contrast_id_tmp[1])
    query_example = torch.cat(
        [
            betas_stack[[subject_id], :, :, :, query_contrast_ids[subject_id]]
            for subject_id in range(batch_size)
        ],
        dim=0,
    )
    query_feature = patchifier(query_example).view(batch_size, 128, -1)
    positive_example = torch.cat(
        [
            betas_stack[[subject_id], :, :, :, positive_contrast_ids[subject_id]]
            for subject_id in range(batch_size)
        ],
        dim=0,
    )
    positive_feature = patchifier(positive_example).view(batch_size, 128, -1)
    num_positive_patches = positive_feature.shape[-1]
    negative_feature = torch.cat(
        [
            patchifier(
                torch.cat(
                    [
                        source_images_stack[
                            [subject_id], :, :, :, query_contrast_ids[subject_id]
                        ]
                        for subject_id in range(batch_size)
                    ],
                    dim=0,
                ).expand(betas[0].shape)
            ).view(batch_size, 128, -1),
            patchifier(
                torch.cat(
                    [
                        source_images_stack[
                            [subject_id], :, :, :, positive_contrast_ids[subject_id]
                        ]
                        for subject_id in range(batch_size)
                    ],
                    dim=0,
                ).expand(betas[0].shape)
            ).view(batch_size, 128, -1),
            patchifier(
                torch.cat(
                    [
                        betas_stack[
                            [subject_id], :, :, :, query_contrast_ids[subject_id]
                        ]
                        for subject_id in range(batch_size)
                    ],
                    dim=0,
                ).expand(betas[0].shape)
            ).view(batch_size, 128, -1)[:, :, torch.randperm(num_positive_patches)],
            patchifier(
                torch.cat(
                    [
                        betas_stack[
                            [subject_id], :, :, :, query_contrast_ids[subject_id]
                        ]
                        for subject_id in range(batch_size)
                    ],
                    dim=0,
                ).expand(betas[0].shape)
            ).view(batch_size, 128, -1)[torch.randperm(batch_size), :, :],
            patchifier(
                torch.cat(
                    [
                        betas_stack[
                            [subject_id], :, :, :, positive_contrast_ids[subject_id]
                        ]
                        for subject_id in range(batch_size)
                    ],
                    dim=0,
                ).expand(betas[0].shape)
            ).view(batch_size, 128, -1)[:, :, torch.randperm(num_positive_patches)],
            patchifier(
                torch.cat(
                    [
                        betas_stack[
                            [subject_id], :, :, :, positive_contrast_ids[subject_id]
                        ]
                        for subject_id in range(batch_size)
                    ],
                    dim=0,
                ).expand(betas[0].shape)
            ).view(batch_size, 128, -1)[torch.randperm(batch_size), :, :],
        ],
        dim=-1,
    )
    return query_feature, positive_feature, negative_feature


def synthesize_mri(T1, T2, PD, acq_params, eps=1e-6):
    """Synthesize MRI image using MRI signal equations

    Parameters
    ----------
    T1 : NxN tensor
        T1 relaxation time map
    T2 : NxN tensor
        T2 relaxation time map
    PD : NxN tensor
        Proton density map
    acq_params: dict
        Acqusition parameters dictionary. Should define PulseSequenceType as either MPRAGE, GRE, SE, or IR-SE.
        If MPRAGE, need InversionTime, RepetionTime, EchoTime, FlipAngle and MagneticFieldStrength.
        If GRE, need InversionTime, RepetionTime, EchoTime, FlipAngle and MagneticFieldStrength.
        If SE, need RepetionTime, EchoTime and MagneticFieldStrength.
        If IR-SE, need InversionTime, RepetionTime, EchoTime and MagneticFieldStrength.
    eps: float
        Small value to avoid division by zero

    Returns
    -------
    signal : NxN tensor
        The synthesized MRI image
    """
    # MPRAGE
    if (
        acq_params["PulseSequenceType"] == 0
        or acq_params["PulseSequenceType"] == "MPRAGE"
    ):
        TI = acq_params["InversionTime"]
        TR = acq_params["RepetitionTime"]
        TE = acq_params["EchoTime"]
        FA = acq_params["FlipAngle"] * np.pi / 180
        B0 = acq_params["MagneticFieldStrength"]

        signal = (
            PD
            * (1 - 2 * torch.exp(-TI / (T1 + eps)) + torch.exp(-TR / (T1 + eps)))
            / (1 + torch.cos(FA) * torch.exp(-TR / (T1 + eps)))
            * torch.sin(FA)
            * torch.exp(-TE / (T2 + eps))
        )

    elif (
        acq_params["PulseSequenceType"] == 1 or acq_params["PulseSequenceType"] == "SE"
    ):
        TR = acq_params["RepetitionTime"]
        TE = acq_params["EchoTime"]
        B0 = acq_params["MagneticFieldStrength"]

        signal = PD * (1 - torch.exp(-TR / (T1 + eps))) * torch.exp(-TE / (T2 + eps))

    elif (
        acq_params["PulseSequenceType"] == 2 or acq_params["PulseSequenceType"] == "GRE"
    ):
        TR = acq_params["RepetitionTime"]
        TE = acq_params["EchoTime"]
        FA = acq_params["FlipAngle"] * torch.pi / 180
        B0 = acq_params["MagneticFieldStrength"]

        signal = (
            PD
            * (1 - torch.exp(-TR / (T1 + eps)))
            / (1 - torch.cos(FA) * torch.exp(-TR / (T1 + eps)))
            * torch.sin(FA)
            * torch.exp(-TE / (T2 + eps))
        )

    elif (
        acq_params["PulseSequenceType"] == 3
        or acq_params["PulseSequenceType"] == "IR-SE"
    ):
        TI = acq_params["InversionTime"]
        TR = acq_params["RepetitionTime"]
        TE = acq_params["EchoTime"]
        B0 = acq_params["MagneticFieldStrength"]

        signal = (
            PD
            * (1 - 2 * torch.exp(-TI / (T1 + eps)) + torch.exp(-TR / (T1 + eps)))
            * torch.exp(-TE / (T2 + eps))
        )

    else:
        raise ValueError(f"Unknown PulseSequenceType {acq_params['PulseSequenceType']}")

    return torch.abs(signal)


def drop_contrasts(exists, p, generator=None):
    """Randomly mark available contrasts as missing with prob p, always keeping >= 1 per sample.

    Use during training so the fusion learns to cope with any subset of inputs.
    """
    exists = exists.bool()
    if p <= 0:
        return exists
    keep = torch.rand(exists.shape, generator=generator, device=exists.device) >= p
    dropped = exists & keep
    empty = ~dropped.any(dim=1) & exists.any(dim=1)
    if empty.any():
        # restore one random available contrast for samples that lost everything
        scores = torch.rand(exists.shape, generator=generator, device=exists.device)
        scores = scores.masked_fill(~exists, -1.0)
        pick = F.one_hot(scores.argmax(dim=1), exists.shape[1]).bool()
        dropped = torch.where(empty[:, None], pick, dropped)
    return dropped


def holdout_one(exists, generator=None):
    """Remove one random available contrast per sample from the input.

    Samples with fewer than 2 available contrasts are left unchanged (nothing to hold out
    without leaving the input empty). Returns the reduced input mask [B, C] bool.
    """
    exists = exists.bool()
    has_two = exists.sum(dim=1) >= 2
    scores = torch.rand(exists.shape, generator=generator, device=exists.device)
    scores = scores.masked_fill(~exists, -1.0)
    held = F.one_hot(scores.argmax(dim=1), exists.shape[1]).bool() & has_two[:, None]
    return exists & ~held


def plot_examples_intra_modality(
    batch_images, batch_outputs, batch_synth_outputs, batch_exists, save_path
):
    pass


def plot_examples_cross_modality(
    batch_images,
    batch_cross_images,
    batch_outputs,
    batch_cross_synth_outputs,
    batch_exists,
    save_path,
):
    pass
