"""squac-inference: estimate quantitative T1/T2/PD maps from co-registered weighted MRI.

Works with every model family in synth_mri.model; the family is detected from the training
YAML (override with --model-type):

  synth           SynthModel            model: {...}                    maps from images only
  gan             GANModel              model.generator                 G conditioned on acq params
  cyclegan        CycleGANModel         model.generator + f_generator   G and learned F on acq params
  theta_cyclegan  ThetaCycleGANModel    model.theta_encoder             G and F on a learned θ

Follows the HACA3 inference design (haca3-test):
  1. load co-registered 3D input volumes (any subset of the trained contrasts),
  2. run the 2D model slice-by-slice in axial, coronal and sagittal planes,
  3. combine the three orientation estimates: with HACA3's pretrained 3D fusion network
     (--fusion-model), or voxel-wise median/mean,
  4. write T1/T2/PD maps (and optionally synthesized contrasts) in the input space.

Example
-------
squac-inference \
    --in-path sub-01_T1w.nii.gz --in-path sub-01_FLAIR.nii.gz \
    --config configs/fusion_gan.yaml \
    --model runs/fusion_gan_2026-11-30/best_generator.pt \
    --fusion-model haca3_fusion.pt \
    --out-prefix out/sub-01

Fusion generators (fusion, fixed_fusion) receive the inputs in the training layout: one slot
per contrast in config.contrasts order, absent contrasts zeroed and flagged absent. Each input
must therefore be identifiable as one of the training contrasts, from a BIDS-style token in
its file name (sub-01_T1w.nii.gz -> T1w) or explicitly with --contrast.

Acquisition parameters (gan, cyclegan) are read from each input's JSON sidecar (same name,
.json) or from --acq-params (one per --in-path, same order), with the training keys:
PulseSequenceType (MPRAGE | SE | GRE | IR-SE), InversionTime, RepetitionTime, EchoTime
(seconds), FlipAngle (degrees), MagneticFieldStrength (tesla). Missing numeric fields are
encoded as absent, as in training. synth and theta_cyclegan models do not use them.

Weights: best_<net>.pt files, or a resumable last.pt (networks are read from its "nets").
Companion networks are found next to --model by replacing "generator" in its file name
(best_generator.pt -> best_theta_encoder.pt, best_f_generator.pt), or given explicitly with
--theta-encoder / --f-generator. For last.pt, pass the same file for all of them.

Contrast synthesis (--synth-acq / --synth-out):
  synth, gan       physics signal equation, physical units (as in training)
  cyclegan         learned F with the given acquisition JSON, dataset-normalized intensities
  theta_cyclegan   learned F with θ taken from a reference image: --synth-acq is a NIfTI
                   of the target contrast (skull-stripped, any space), HACA3-style
"""

import argparse
import json
import re
import sys
import types
from pathlib import Path

import nibabel as nib
import numpy as np
import torch
import yaml

from ..config import Config, CycleGANConfig, GANConfig, ThetaCycleGANConfig
from ..model import FUSION_GENERATORS, GANModel, models
from ..modules import HACA3FusionNet, ThetaEncoder
from ..utils import synthesize_mri

IMAGE_DIM = 224  # training slice size
ORIENTATIONS = ("axial", "coronal", "sagittal")
SEQ_TYPES = {"MPRAGE": 0, "SE": 1, "GRE": 2, "IR-SE": 3}
ACQ_FIELDS = [
    "InversionTime",
    "RepetitionTime",
    "EchoTime",
    "FlipAngle",
    "MagneticFieldStrength",
]
MAP_NAMES = ["T1map", "T2starmap", "PDmap"]
MODEL_TYPES = ("synth", "gan", "cyclegan", "theta_cyclegan")
CONFIG_CLASSES = {
    "synth": Config,
    "gan": GANConfig,
    "cyclegan": CycleGANConfig,
    "theta_cyclegan": ThetaCycleGANConfig,
}


# ----------------------------------------------------------------------------- I/O


def load_acq_params(path):
    """Read one acquisition-parameter JSON into the dataset's numeric convention."""
    with open(path) as f:
        raw = json.load(f)
    if "PulseSequenceType" not in raw:
        raise ValueError(f"PulseSequenceType not found in {path}")

    pst = raw["PulseSequenceType"]
    pst = SEQ_TYPES.get(pst, -1) if isinstance(pst, str) else int(pst)
    if pst < 0:
        raise ValueError(
            f"{path}: unsupported PulseSequenceType {raw['PulseSequenceType']!r}; "
            f"expected one of {list(SEQ_TYPES)}"
        )

    acq = {"PulseSequenceType": pst}
    for k in ACQ_FIELDS:
        acq[k] = float(raw.get(k, -1))

    # Units guard: the physics model and conditioning assume seconds (BIDS).
    for k in ("RepetitionTime", "EchoTime", "InversionTime"):
        if acq[k] > 30:
            raise ValueError(
                f"{path}: {k}={acq[k]} looks like milliseconds; times must be in seconds"
            )
    return acq


def sidecar_for(image_path):
    name = image_path.name
    for ext in (".nii.gz", ".nii"):
        if name.endswith(ext):
            return image_path.with_name(name[: -len(ext)] + ".json")
    return image_path.with_suffix(".json")


def is_nifti(path):
    return str(path).endswith((".nii", ".nii.gz"))


def load_volumes(paths, reorient=True):
    """Load co-registered volumes; optionally reorient to RAS. Returns arrays + reference image."""
    ref = nib.load(str(paths[0]))
    vols = []
    for p in paths:
        img = nib.load(str(p))
        if img.shape[:3] != ref.shape[:3] or not np.allclose(
            img.affine, ref.affine, atol=1e-3
        ):
            raise ValueError(
                f"{p} is not in the same space as {paths[0]}; co-register the inputs first"
            )
        vols.append(_as_array(img, reorient))
    return vols, ref


def _as_array(img, reorient):
    if reorient:
        img = nib.as_closest_canonical(img)
    data = np.asarray(img.get_fdata(dtype=np.float32))
    return data[..., 0] if data.ndim == 4 else data


def to_input_space(vol, ref, reorient=True):
    """Undo the RAS reorientation so outputs line up voxel-for-voxel with the inputs."""
    if not reorient:
        return vol
    orig = nib.orientations.io_orientation(ref.affine)
    ras = nib.orientations.axcodes2ornt(("R", "A", "S"))
    return nib.orientations.apply_orientation(
        vol, nib.orientations.ornt_transform(ras, orig)
    )


def save_nifti(vol, ref, path):
    img = nib.Nifti1Image(vol.astype(np.float32), ref.affine)
    img.set_qform(ref.affine, code=int(ref.header["qform_code"]) or 1)
    img.set_sform(ref.affine, code=int(ref.header["sform_code"]) or 1)
    img.header.set_xyzt_units(*ref.header.get_xyzt_units())
    path.parent.mkdir(parents=True, exist_ok=True)
    nib.save(img, str(path))


# ----------------------------------------------------------------------- slicing


def get_slices(vol, orientation):
    """[X, Y, Z] -> [N, H, W] stack of 2D slices for one orientation.

    NOTE: the in-plane layout must match how your training slices were written. If your
    slicing script transposed/flipped slices, apply the same op here and its inverse in
    put_slices.
    """
    if orientation == "axial":
        return np.moveaxis(vol, 2, 0)  # [Z, X, Y]
    if orientation == "coronal":
        return np.moveaxis(vol, 1, 0)  # [Y, X, Z]
    if orientation == "sagittal":
        return vol  # [X, Y, Z]
    raise ValueError(orientation)


def put_slices(stack, orientation):
    """Inverse of get_slices for a channel stack: [N, Ch, H, W] -> [Ch, X, Y, Z]."""
    if orientation == "axial":
        return np.moveaxis(stack, 0, -1)  # [Ch, X, Y, Z]
    if orientation == "coronal":
        return np.moveaxis(stack, 0, -2)  # [Ch, X, Y, Z]
    if orientation == "sagittal":
        return np.moveaxis(stack, 0, 1)  # [Ch, X, Y, Z]
    raise ValueError(orientation)


def pad_or_crop(stack, size=IMAGE_DIM):
    """Center pad/crop the last two dims to size x size. Returns array and the inverse op."""
    h, w = stack.shape[-2:]
    out = np.zeros(stack.shape[:-2] + (size, size), dtype=np.float32)

    def spans(n):
        if n <= size:
            o = (size - n) // 2
            return slice(o, o + n), slice(0, n)  # (dst in padded, src in original)
        o = (n - size) // 2
        return slice(0, size), slice(o, o + size)

    (dh, sh), (dw, sw) = spans(h), spans(w)
    out[..., dh, dw] = stack[..., sh, sw]

    def invert(padded):
        res = np.zeros(padded.shape[:-2] + (h, w), dtype=np.float32)
        res[..., sh, sw] = padded[..., dh, dw]
        return res

    return out, invert


def normalize_slices(x):
    """Per-slice 99.99th-percentile scaling + clip, identical to the training dataset."""
    p = torch.quantile(x.flatten(-2), 0.9999, dim=-1)[..., None, None]
    return (x / (p + 1e-5)).clamp(0.0, 5.0)


def iterate_slices(vols, mask, orientation, batch_size, device):
    """Yield (start, x [n, C, S, S] raw, m [n, 1, S, S]) per batch, plus the inverse op."""
    imgs = np.stack([get_slices(v, orientation) for v in vols], axis=1)  # [N, C, H, W]
    msk = get_slices(mask, orientation)[:, None]  # [N, 1, H, W]
    imgs, invert = pad_or_crop(imgs)
    msk, _ = pad_or_crop(msk)

    def batches():
        for s in range(0, imgs.shape[0], batch_size):
            yield (
                s,
                torch.from_numpy(imgs[s : s + batch_size]).to(device),
                torch.from_numpy(msk[s : s + batch_size]).to(device),
            )

    return imgs.shape[0], batches(), invert


# --------------------------------------------------------------------- estimators
#
# Every model family exposes the same interface to the CLI:
#   needs_acq                              does prediction need acquisition JSONs?
#   set_inputs(vols, mask, acq, names, ...) per-subject setup (conditioning, θ)
#   predict(x, m, exists) -> [N, 3, H, W]  maps (s, s, fraction) from normalized slices
#   check_synth(path)                      validate one --synth-acq argument
#   synthesize(maps, mask, path, ...)      [X, Y, Z] synthesized contrast


def _load_state(net, path, device, keys=("generator", "model")):
    """Load weights from a plain state_dict, or pick the net out of a checkpoint dict
    (last.pt keeps every network under "nets")."""
    state = torch.load(str(path), map_location=device, weights_only=False)
    if isinstance(state, dict) and isinstance(state.get("nets"), dict):  # last.pt
        state = state["nets"]
    if isinstance(state, dict):
        for k in keys:
            if k in state and isinstance(state[k], dict):
                state = state[k]
                break
    net.load_state_dict(state)
    return net.to(device).eval()


def companion_path(generator_path, name, override=None):
    """best_generator.pt -> best_<name>.pt (same for generator_epoch_3_batch_199.pt);
    last.pt holds every network, so it is its own companion."""
    if override is not None:
        path = Path(override)
    elif generator_path.name == "last.pt":
        path = generator_path
    elif "generator" in generator_path.name:
        path = generator_path.with_name(
            generator_path.name.replace("generator", name, 1)
        )
    else:
        raise FileNotFoundError(
            f"cannot derive the {name} weights from {generator_path.name}; "
            f"pass --{name.replace('_', '-')}"
        )
    if not path.exists():
        raise FileNotFoundError(f"{name} weights not found: {path}")
    return path


def encode_conditions(acq_list, device):
    """Encode each input's acquisition parameters exactly as during training -> [C, cond_ch]."""
    acq = {
        k: torch.tensor([a[k] for a in acq_list], dtype=torch.float32)
        for k in ["PulseSequenceType"] + ACQ_FIELDS
    }
    acq["PulseSequenceType"] = acq["PulseSequenceType"].long()
    shim = types.SimpleNamespace(device=device)  # _encode_acq only reads self.device
    return GANModel._encode_acq(shim, acq).flatten(1)


def mean_over_present(per_contrast, exists):
    """per_contrast [N, C, 3, H, W], exists [N, C] -> mean over the contrasts in each slice."""
    w = exists.float()[:, :, None, None, None]
    return (per_contrast * w).sum(1) / w.sum(1).clamp_min(1.0)


def training_slots(names, contrasts):
    """Index of each input in the training contrast order (config.contrasts)."""
    unknown = [n for n in names if n not in contrasts]
    if unknown or len(set(names)) != len(names):
        raise ValueError(
            f"fusion models need each input named as a distinct one of {contrasts} "
            f"(got {names}); use --contrast"
        )
    return [contrasts.index(n) for n in names]


def to_slots(x, exists, slots, n_slots):
    """[N, C_in, H, W] inputs -> [N, C_train, H, W] in training order; absent slots 0/False."""
    full = x.new_zeros(x.shape[0], n_slots, *x.shape[-2:])
    ex = exists.new_zeros(x.shape[0], n_slots)
    full[:, slots] = x
    ex[:, slots] = exists
    return full, ex


class PhysicsSynthesis:
    """--synth-acq is an acquisition JSON; contrasts come from the signal equations."""

    def check_synth(self, path):
        if not path.exists() or is_nifti(path):
            raise ValueError(
                f"--synth-acq must be an acquisition JSON for this model: {path}"
            )

    @torch.no_grad()
    def synthesize(self, maps, mask, path, orientations, batch_size):
        t1, t2, pd = (torch.from_numpy(maps[i]) for i in range(3))
        acq = {
            k: torch.tensor(v, dtype=torch.float32)
            for k, v in load_acq_params(path).items()
        }
        return synthesize_mri(t1, t2, pd, acq).numpy() * mask


class SynthEstimator(PhysicsSynthesis):
    """SynthModel: maps from images alone; how contrasts are combined depends on config.model."""

    needs_acq = False

    def __init__(self, config, weights, device):
        self.config, self.device = config, device
        self.kind = config.model
        self.net = _load_state(
            models[config.model](config.model_options), weights, device
        )

    def set_inputs(self, vols, mask, acq_list, names, orientations, batch_size):
        self.channels = None
        if (
            self.kind == "simple_unet"
        ):  # fixed input channels, in config.contrasts order
            missing = [n for n in names if n not in self.config.contrasts]
            if missing:
                raise ValueError(
                    f"simple_unet needs contrasts from {self.config.contrasts}; got {missing} "
                    f"(name inputs with --contrast)"
                )
            self.channels = [self.config.contrasts.index(n) for n in names]

    def predict(self, x, m, exists):
        if self.kind == "simple_unet":
            full = x.new_zeros(x.shape[0], len(self.config.contrasts), *x.shape[-2:])
            full[:, self.channels] = x  # absent contrasts stay 0
            return self.net(full, m) * m
        per = torch.stack(
            [self.net(x[:, c : c + 1], m) for c in range(x.shape[1])], dim=1
        )
        if self.kind == "unet_with_attention":
            params = list(per.permute(0, 2, 1, 3, 4).unbind(dim=1))  # P x [N, C, H, W]
            ex = exists.float()[:, :, None, None].expand(-1, -1, *x.shape[-2:])
            return self.net.fuse(params, ex) * m
        return mean_over_present(per, exists) * m


class GANEstimator(PhysicsSynthesis):
    """GANModel: generator conditioned on the encoded acquisition parameters."""

    needs_acq = True

    def __init__(self, config, weights, device):
        self.config, self.device = config, device
        self.fusion = config.generator in FUSION_GENERATORS
        self.net = _load_state(
            models[config.generator](config.generator_options), weights, device
        )

    def set_inputs(self, vols, mask, acq_list, names, orientations, batch_size):
        cond = encode_conditions(acq_list, self.device)  # [C_in, cond_ch]
        if self.fusion:
            contrasts = list(self.config.contrasts)
            self.slots = training_slots(names, contrasts)
            full = cond.new_zeros(len(contrasts), cond.shape[1])
            full[self.slots] = cond  # absent contrasts: all-zero code, as in training
            cond = full
        self.cond = cond

    def predict(self, x, m, exists):
        if self.fusion:
            x, exists = to_slots(x, exists, self.slots, len(self.config.contrasts))
            cond = self.cond[None].expand(x.shape[0], -1, -1)  # [N, C_train, cond_ch]
            return self.net(x, m, cond, exists)
        # single-contrast generator: one estimate per input contrast, then their mean
        cond = self.cond[None].expand(x.shape[0], -1, -1)  # [N, C_in, cond_ch]
        per = torch.stack(
            [
                self.net(x[:, c : c + 1], m, condition=cond[:, c, :, None, None]) * m
                for c in range(x.shape[1])
            ],
            dim=1,
        )
        return mean_over_present(per, exists)


def slicewise(fn, maps, mask, orientations, batch_size, device):
    """Apply fn(maps [n, 3, S, S], m [n, 1, S, S]) -> [n, S, S] over every orientation,
    and combine the orientations voxel-wise with the median -> [X, Y, Z]."""
    outs = []
    for o in orientations:
        n, batches, invert = iterate_slices(list(maps), mask, o, batch_size, device)
        out = np.zeros((n, 1, IMAGE_DIM, IMAGE_DIM), dtype=np.float32)
        for s, y, m in batches:
            keep = m.flatten(1).amax(-1) > 0
            if keep.any():
                res = np.zeros((y.shape[0], IMAGE_DIM, IMAGE_DIM), dtype=np.float32)
                res[keep.cpu().numpy()] = fn(y[keep], m[keep]).float().cpu().numpy()
                out[s : s + y.shape[0], 0] = res
        outs.append(put_slices(invert(out), o)[0])
    return np.median(np.stack(outs), axis=0) * mask


class CycleGANEstimator(GANEstimator):
    """CycleGANModel: G as in GANModel; synthesis through the learned F."""

    def __init__(self, config, weights, device, f_weights=None):
        super().__init__(config, weights, device)
        self.f_net = _load_state(
            models[config.f_generator](config.f_generator_options),
            companion_path(weights, "f_generator", f_weights),
            device,
            keys=("f_generator",),
        )
        self.quant_scales = torch.tensor(config.quant_scales, device=device).view(
            1, -1, 1, 1
        )

    @torch.no_grad()
    def synthesize(self, maps, mask, path, orientations, batch_size):
        acq = load_acq_params(path)
        cond = encode_conditions([acq], self.device)  # [1, cond_ch]

        def F(y, m):
            c = cond[:, :, None, None].expand(y.shape[0], -1, -1, -1)
            img = self.f_net(y / self.quant_scales, m, condition=c)
            img = img[:, 0] * m[:, 0]
            if self.config.f_physics_residual:
                a = {
                    k: torch.tensor(v, dtype=torch.float32, device=y.device)
                    for k, v in acq.items()
                }
                phys = synthesize_mri(y[:, 0], y[:, 1], y[:, 2], a) * m[:, 0]
                img = img + normalize_slices(phys)
            return img

        return slicewise(F, maps, mask, orientations, batch_size, self.device)


class ThetaEstimator:
    """ThetaCycleGANModel: G and F conditioned on θ estimated from each input image.
    No acquisition parameters are used anywhere."""

    needs_acq = False

    def __init__(self, config, weights, device, f_weights=None, theta_weights=None):
        self.config, self.device = config, device
        if config.generator not in FUSION_GENERATORS:
            raise ValueError(f"theta_cyclegan expects generator in {FUSION_GENERATORS}")
        self.net = _load_state(
            models[config.generator](config.generator_options), weights, device
        )
        self.encoder = _load_state(
            ThetaEncoder(theta_dim=config.theta_dim, **config.theta_encoder_options),
            companion_path(weights, "theta_encoder", theta_weights),
            device,
            keys=("theta_encoder",),
        )
        self.weights, self.f_override = weights, f_weights
        self.f_net = None  # loaded only when synthesizing
        self.quant_scales = torch.tensor(config.quant_scales, device=device).view(
            1, -1, 1, 1
        )

    @torch.no_grad()
    def volume_theta(self, vol, mask, orientations, batch_size):
        """θ of one volume: brain-area-weighted mean of the slice codes over all orientations."""
        num = torch.zeros(self.config.theta_dim, device=self.device)
        den = torch.zeros((), device=self.device)
        for o in orientations:
            _, batches, _ = iterate_slices([vol], mask, o, batch_size, self.device)
            for _, x, m in batches:
                area = m.flatten(1).sum(-1)
                keep = (area > 0) & (x.flatten(1).amax(-1) > 0)
                if keep.any():
                    th = self.encoder(normalize_slices(x[keep]), m[keep])  # [n, d]
                    num += (th * area[keep, None]).sum(0)
                    den += area[keep].sum()
        if den == 0:
            raise ValueError("no non-empty slices to estimate θ from")
        return num / den

    def set_inputs(self, vols, mask, acq_list, names, orientations, batch_size):
        theta = torch.stack(
            [self.volume_theta(v, mask, orientations, batch_size) for v in vols]
        )  # [C_in, d]
        for name, th in zip(names, theta.cpu().numpy()):
            print(f"  θ({name}) = {[round(float(v), 4) for v in th]}")
        contrasts = list(self.config.contrasts)
        self.slots = training_slots(names, contrasts)
        self.theta = theta.new_zeros(len(contrasts), theta.shape[1])
        self.theta[self.slots] = theta  # absent slots are masked by exists=False

    def predict(self, x, m, exists):
        x, exists = to_slots(x, exists, self.slots, len(self.config.contrasts))
        return self.net(x, m, self.theta[None].expand(x.shape[0], -1, -1), exists)

    def check_synth(self, path):
        if not path.exists() or not is_nifti(path):
            raise ValueError(
                f"--synth-acq for theta_cyclegan must be a reference NIfTI of the target "
                f"contrast (θ is read from it): {path}"
            )

    @torch.no_grad()
    def synthesize(self, maps, mask, path, orientations, batch_size):
        if self.f_net is None:
            self.f_net = _load_state(
                models[self.config.f_generator](self.config.f_generator_options),
                companion_path(self.weights, "f_generator", self.f_override),
                self.device,
                keys=("f_generator",),
            )
        ref = _as_array(nib.load(str(path)), reorient=True)
        theta = self.volume_theta(
            ref, (ref > 0).astype(np.float32), orientations, batch_size
        )
        print(f"  θ({path.name}) = {[round(float(v), 4) for v in theta.cpu()]}")

        def F(y, m):
            cond = theta[None, :, None, None].expand(y.shape[0], -1, -1, -1)
            return self.f_net(y / self.quant_scales, m, condition=cond)[:, 0] * m[:, 0]

        return slicewise(F, maps, mask, orientations, batch_size, self.device)


def detect_model_type(config_path):
    """Model family from the training YAML's model section."""
    with open(config_path) as f:
        model = (yaml.safe_load(f) or {}).get("model", {})
    if isinstance(model, dict):
        if "theta_encoder" in model:
            return "theta_cyclegan"
        if "f_generator" in model:
            return "cyclegan"
        if "generator" in model:
            return "gan"
    return "synth"


def build_estimator(
    model_type, config_path, weights, device, f_weights=None, theta_weights=None
):
    config = CONFIG_CLASSES[model_type].from_yaml(str(config_path))
    if model_type == "synth":
        return SynthEstimator(config, weights, device)
    if model_type == "gan":
        return GANEstimator(config, weights, device)
    if model_type == "cyclegan":
        return CycleGANEstimator(config, weights, device, f_weights)
    return ThetaEstimator(config, weights, device, f_weights, theta_weights)


def contrast_name(path, contrasts, override=None):
    """Contrast of an input: --contrast, else a BIDS-style token of the file name (_T1w)."""
    if override is not None:
        return override
    tokens = re.split(r"[_.\-]", path.name)
    hits = [c for c in contrasts if c in tokens]
    return hits[0] if hits else path.name


# ----------------------------------------------------------------- 2D inference


@torch.no_grad()
def estimate_orientation(
    predict, vols, mask, orientation, batch_size, device, tta_shifts=(0,)
):
    """Run the model over all slices of one orientation -> maps [3, X, Y, Z] (RAS grid).

    tta_shifts: pixel shifts averaged over in both in-plane axes (len(tta_shifts)**2 passes).
    Each pass rolls the slices by (dy, dx), runs the model, and rolls the output back,
    so every pass predicts the same anatomy at the same place. The decoder's stride-2
    upsampling leaves a grid fixed to absolute pixel positions (period 2, 4, 8 or 16), which
    does move relative to the anatomy; a shift of half its period inverts it, so averaging
    shifts {0, P/2} cancels a period-P grid. (0,) = a single pass, no averaging.
    """
    n, batches, invert = iterate_slices(vols, mask, orientation, batch_size, device)
    shifts = list(tta_shifts) or [0]
    out = np.zeros((n, 3, IMAGE_DIM, IMAGE_DIM), dtype=np.float32)
    for s, x, m in batches:
        exists = x.flatten(2).amax(-1) > 0  # contrast present in slice
        keep = exists.any(dim=1) & (m.flatten(1).amax(-1) > 0)
        if not keep.any():
            continue
        x = normalize_slices(x)
        xk, mk, ek = x[keep], m[keep], exists[keep]

        acc = torch.zeros(xk.shape[0], 3, *xk.shape[-2:], device=device)
        for dy in shifts:
            for dx in shifts:

                def roll(t, sign):
                    return torch.roll(t, shifts=(sign * dy, sign * dx), dims=(-2, -1))

                acc += roll(predict(roll(xk, 1), roll(mk, 1), ek).float(), -1)
        out[s : s + x.shape[0]][keep.cpu().numpy()] = (
            (acc / len(shifts) ** 2).cpu().numpy()
        )

    return put_slices(invert(out), orientation)  # [3, X, Y, Z]


# ------------------------------------------------------- HACA3 orientation fusion


def load_haca3_fusion(path, device):
    ckpt = torch.load(str(path), map_location=device)
    state = (
        ckpt["fusion_net"] if isinstance(ckpt, dict) and "fusion_net" in ckpt else ckpt
    )
    net = HACA3FusionNet(in_ch=3, out_ch=1)
    net.load_state_dict(state)
    return net.to(device).eval()


def pad_volume(vol, size=IMAGE_DIM):
    """Center-pad the last three dims to at least size^3 (HACA3 fuses in a 224^3 grid,
    and InstanceNorm statistics depend on that padding). Returns array + inverse."""
    shape = vol.shape[-3:]
    target = [max(size, n) for n in shape]
    offs = [(t - n) // 2 for t, n in zip(target, shape)]
    out = np.zeros(vol.shape[:-3] + tuple(target), dtype=np.float32)
    sl = tuple(slice(o, o + n) for o, n in zip(offs, shape))
    out[(...,) + sl] = vol
    return out, (lambda padded: padded[(...,) + sl])


@torch.no_grad()
def fuse_with_haca3(estimates, mask, fusion_net, device):
    """Fuse per-orientation maps with HACA3's pretrained fusion network, map by map.

    estimates: [3 orientations (axial, coronal, sagittal), 3 maps, X, Y, Z]
    Follows haca3 combine_images: scale each input by its 95th percentile and clip to
    [0, 5], pad to 224^3, permute to the network's [Z, Y, X] layout, fuse, undo.
    One shared scale per map keeps the three orientations comparable and lets us return
    to physical units. Voxels where any input hit the clip (e.g. CSF on T2 maps) fall
    back to the median so quantitative values are never truncated.
    """
    fused = np.empty(estimates.shape[1:], dtype=np.float32)
    for m in range(estimates.shape[1]):
        vols = estimates[:, m]  # [3, X, Y, Z]
        scale = float(np.percentile(vols, 95)) + 1e-5
        x = vols / scale
        clipped = (x > 5.0).any(axis=0)
        x = np.clip(x, 0.0, 5.0)

        x, unpad = pad_volume(x)
        t = torch.from_numpy(np.ascontiguousarray(x.transpose(0, 3, 2, 1)))[None].to(
            device
        )  # [1,3,Z,Y,X]
        with torch.autocast(device_type=device.type, enabled=device.type == "cuda"):
            y = fusion_net(t)
        y = unpad(y.float()[0, 0].cpu().numpy().transpose(2, 1, 0)) * scale  # [X, Y, Z]

        median = np.median(vols, axis=0)
        fused[m] = np.where(clipped, median, y) * mask
    return fused


# --------------------------------------------------------------------------- CLI


def main(args=None):
    args = sys.argv[1:] if args is None else args
    parser = argparse.ArgumentParser(
        description="Estimate T1/T2/PD maps from co-registered weighted MRI with a trained "
        "SynthModel, GANModel, CycleGANModel or ThetaCycleGANModel."
    )
    parser.add_argument(
        "--in-path",
        type=Path,
        action="append",
        required=True,
        help="Input weighted image (repeat for each contrast). Must be co-registered.",
    )
    parser.add_argument(
        "--acq-params",
        type=Path,
        action="append",
        default=[],
        help="Acquisition JSON per --in-path (same order). Default: each input's sidecar. "
        "Used by gan and cyclegan models only.",
    )
    parser.add_argument(
        "--config", type=Path, required=True, help="Training YAML config of the model."
    )
    parser.add_argument(
        "--model",
        type=Path,
        required=True,
        help="Generator weights (best_generator.pt, or last.pt; best_model.pt for SynthModel).",
    )
    parser.add_argument(
        "--model-type",
        choices=MODEL_TYPES,
        default=None,
        help="Model family. Default: detected from the config's model section.",
    )
    parser.add_argument(
        "--theta-encoder",
        type=Path,
        default=None,
        help="theta_cyclegan: θ-encoder weights. Default: --model with 'generator' -> "
        "'theta_encoder' in the file name (or last.pt itself).",
    )
    parser.add_argument(
        "--f-generator",
        type=Path,
        default=None,
        help="cyclegan/theta_cyclegan synthesis: F weights. Default: --model with "
        "'generator' -> 'f_generator' in the file name (or last.pt itself).",
    )
    parser.add_argument(
        "--contrast",
        action="append",
        default=[],
        help="Contrast name per --in-path (same order), e.g. T1w, matching the training "
        "config's contrasts. Default: read from the file name (BIDS token). Needed by "
        "fusion generators and SynthModel simple_unet when file names don't carry it.",
    )
    parser.add_argument(
        "--out-prefix",
        type=Path,
        required=True,
        help="Output prefix; writes <prefix>_T1map.nii.gz, _T2starmap, _PDmap.",
    )
    parser.add_argument(
        "--mask",
        type=Path,
        default=None,
        help="Brain mask in input space. Default: voxels non-zero in any input "
        "(inputs are expected to be skull-stripped, as in training).",
    )
    parser.add_argument(
        "--orientations", nargs="+", choices=ORIENTATIONS, default=list(ORIENTATIONS)
    )
    parser.add_argument(
        "--fusion-model",
        type=Path,
        default=None,
        help="HACA3 pretrained fusion network (checkpoint with 'fusion_net'). "
        "Fuses the axial/coronal/sagittal estimates; requires all three.",
    )
    parser.add_argument(
        "--combine",
        choices=["median", "mean"],
        default="median",
        help="Combination used when --fusion-model is not given.",
    )
    parser.add_argument(
        "--time-units", choices=["s", "ms"], default="s", help="Units for T1/T2 output."
    )
    parser.add_argument(
        "--pd-percent",
        action="store_true",
        help="Write PD in percent instead of fraction.",
    )
    parser.add_argument(
        "--synth-acq",
        type=Path,
        action="append",
        default=[],
        help="Contrast to synthesize from the maps (repeatable): an acquisition JSON, or "
        "for theta_cyclegan a reference NIfTI of the target contrast.",
    )
    parser.add_argument(
        "--synth-out",
        type=Path,
        action="append",
        default=[],
        help="Output path for each --synth-acq image (same order).",
    )
    parser.add_argument(
        "--save-intermediate",
        action="store_true",
        help="Also write per-orientation maps before combination.",
    )
    parser.add_argument(
        "--no-reorient",
        dest="reorient",
        action="store_false",
        help="Do not reorient to RAS (use if training slices were cut without reorienting).",
    )
    parser.add_argument(
        "--tta-shifts",
        type=int,
        nargs="+",
        default=[0],
        help="Test-time augmentation by pixel shifts: average the model over every "
        "(dy, dx) pair from this list (len^2 passes) to cancel the decoder's grid. A grid "
        "repeating every P voxels is removed by '0 P/2': '--tta-shifts 0 4' for 8 voxels "
        "(4 passes); '0 2 4 6' also removes 4 (16 passes). Default 0 = single pass.",
    )
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument(
        "--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu"
    )
    args = parser.parse_args(args)

    # ==== CHECK ARGUMENTS ====
    if args.acq_params and len(args.acq_params) != len(args.in_path):
        parser.error(
            "Number of '--acq-params' and '--in-path' options should be the same."
        )
    if args.contrast and len(args.contrast) != len(args.in_path):
        parser.error(
            "Number of '--contrast' and '--in-path' options should be the same."
        )
    if len(args.synth_acq) != len(args.synth_out):
        parser.error(
            "Number of '--synth-acq' and '--synth-out' options should be the same."
        )
    if any(t < 0 or t >= IMAGE_DIM for t in args.tta_shifts):
        parser.error(f"--tta-shifts values must be between 0 and {IMAGE_DIM - 1}")
    if args.fusion_model is not None:
        if list(args.orientations) != list(ORIENTATIONS):
            parser.error(
                "--fusion-model needs all three orientations in order: axial coronal sagittal"
            )
        if not args.fusion_model.exists():
            parser.error(f"Fusion model not found: {args.fusion_model}")

    text_div = "=" * 10
    print(f"{text_div} BEGIN SQUAC {text_div}")
    device = torch.device(args.device)

    # ==== MODEL ====
    model_type = args.model_type or detect_model_type(args.config)
    try:
        estimator = build_estimator(
            model_type,
            args.config,
            args.model,
            device,
            args.f_generator,
            args.theta_encoder,
        )
        for p in args.synth_acq:
            estimator.check_synth(p)
    except (FileNotFoundError, ValueError) as e:
        parser.error(str(e))
    print(f"  model type: {model_type}")

    acq_list = [None] * len(args.in_path)
    if estimator.needs_acq:
        acq_paths = args.acq_params or [sidecar_for(p) for p in args.in_path]
        for p in acq_paths:
            if not p.exists():
                parser.error(
                    f"Acquisition parameters not found: {p} (pass --acq-params)"
                )
        try:
            acq_list = [load_acq_params(p) for p in acq_paths]
        except ValueError as e:
            parser.error(str(e))
    elif args.acq_params:
        print(
            f"  note: {model_type} does not use acquisition parameters; --acq-params ignored"
        )

    # ==== INPUTS ====
    contrasts = list(getattr(estimator.config, "contrasts", None) or [])
    names = [
        contrast_name(p, contrasts, args.contrast[i] if args.contrast else None)
        for i, p in enumerate(args.in_path)
    ]
    try:
        vols, ref = load_volumes(args.in_path, args.reorient)
    except ValueError as e:
        parser.error(str(e))
    if args.mask is not None:
        mask = load_volumes([args.mask], args.reorient)[0][0]
        if mask.shape != vols[0].shape:
            parser.error("--mask must be in the same space as the inputs")
        mask = (mask > 0).astype(np.float32)
    else:
        mask = (np.max(np.stack(vols), axis=0) > 0).astype(np.float32)
    vols = [v * mask for v in vols]
    for p, n, a in zip(args.in_path, names, acq_list):
        print(f"  input {p.name} [{n}]" + (f": {a}" if a is not None else ""))
    try:
        estimator.set_inputs(
            vols, mask, acq_list, names, args.orientations, args.batch_size
        )
    except ValueError as e:
        parser.error(str(e))
    if len(args.tta_shifts) > 1:
        print(
            f"  shift TTA {args.tta_shifts}: {len(args.tta_shifts) ** 2} passes per slice"
        )

    # ==== 2D INFERENCE PER ORIENTATION ====
    estimates = []
    for orientation in args.orientations:
        print(f"{text_div} {orientation.upper()} {text_div}")
        est = estimate_orientation(
            estimator.predict,
            vols,
            mask,
            orientation,
            args.batch_size,
            device,
            args.tta_shifts,
        )
        estimates.append(est)
        if args.save_intermediate:
            for i, name in enumerate(MAP_NAMES):
                name = "T2starmap" if name == "T2map" else name
                out = Path(f"{args.out_prefix}_{orientation}_{name}.nii.gz")
                save_nifti(to_input_space(est[i] * mask, ref, args.reorient), ref, out)

    # ==== COMBINE ORIENTATIONS ====
    stack = np.stack(estimates)  # [O, 3, X, Y, Z]
    if args.fusion_model is not None:
        print(f"{text_div} START FUSION (HACA3 fusion net) {text_div}")
        fusion_net = load_haca3_fusion(args.fusion_model, device)
        maps = fuse_with_haca3(stack, mask, fusion_net, device)
    else:
        print(f"{text_div} COMBINE ({args.combine}) {text_div}")
        maps = (
            np.median(stack, axis=0) if args.combine == "median" else stack.mean(axis=0)
        ) * mask

    scale = [1000.0 if args.time_units == "ms" else 1.0] * 2 + [
        100.0 if args.pd_percent else 1.0
    ]
    for i, name in enumerate(MAP_NAMES):
        out = Path(f"{args.out_prefix}_{name}.nii.gz")
        save_nifti(to_input_space(maps[i] * scale[i], ref, args.reorient), ref, out)
        print(f"  wrote {out}")

    # ==== OPTIONAL: SYNTHESIZE CONTRASTS FROM THE MAPS ====
    for spec, out in zip(args.synth_acq, args.synth_out):
        img = estimator.synthesize(maps, mask, spec, args.orientations, args.batch_size)
        save_nifti(to_input_space(img, ref, args.reorient), ref, out)
        print(f"  wrote {out}")

    print(f"{text_div} DONE {text_div}")


if __name__ == "__main__":
    main()
