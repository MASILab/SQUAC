import os
from glob import glob
import torch
from torch.utils.data.dataset import Dataset
from torch.utils.data import Sampler, BatchSampler, SubsetRandomSampler
import numpy as np
from torchvision.transforms import Compose, Pad, CenterCrop, ToTensor, ToPILImage
import torchio as tio
import nibabel as nib
import pandas as pd 
from pathlib import Path
from collections import defaultdict
import random
from itertools import islice
import json

default_transform = Compose([Pad(40), CenterCrop([224, 224])])
transform_dict = {
    tio.RandomMotion(degrees=(15, 30), translation=(10, 20)): 0.25,
    tio.RandomNoise(std=(0.01, 0.1)): 0.25,
    tio.RandomGhosting(num_ghosts=(4, 10)): 0.25,
    tio.RandomBiasField(): 0.25,
}
degradation_transform = tio.OneOf(transform_dict)


def get_tensor_from_fpath(fpath, normalization_method):
    if os.path.exists(fpath):
        image = np.squeeze(nib.load(fpath).get_fdata().astype(np.float32)).transpose([1, 0])
        if normalization_method == "wm":
            image = image / 2.0
        elif normalization_method in (None, "none"):
            pass
        else:
            p99 = np.percentile(image.flatten(), 99.99)
            image = np.clip(image / (p99 + 1e-5), 0.0, 5.0)
        image = default_transform(torch.from_numpy(image)[None])   # [1, 224, 224] float32
    else:
        image = torch.ones([1, 224, 224])
    return image


def background_removal(image_dicts, contrast_names):
    num_contrasts = len(contrast_names)
    mask = torch.ones((1, 224, 224))
    for image_dict in image_dicts:
        mask = mask * image_dict["image"].ge(1e-8)
    for i in range(num_contrasts):
        if image_dicts[i]["exists"] == 1:
            image_dicts[i]["image"] = image_dicts[i]["image"] * mask
            image_dicts[i]["image_degrade"] = image_dicts[i]["image_degrade"] * mask
            image_dicts[i]["mask"] = mask.bool()
        else:
            image_dicts[i]["mask"] = mask.bool()
    return image_dicts


class ContrastDataset(Dataset):
    def __init__(
        self,
        dataset_dir,
        contrasts,
        orientations,
        mode="train",
        normalization_method="01",
        with_params=False,
        sampler_gives_contrast=False,
    ):
        self.mode = mode
        self.orientations = orientations
        self.contrasts = contrasts

        self.sampler_gives_contrast = sampler_gives_contrast
        self.with_params = with_params

        # Search dataset_dir / mode / * for sessions
        self.dataset_dir = dataset_dir
        self.session_dirs = os.listdir(os.path.join(self.dataset_dir, self.mode))

        self.first_img_paths, self.site_ids, self.images = self._get_file_paths()

        # Get max # of images in sessions (max # of img-* dirs in session_dirs
        self.n_contrasts = max([len(img) for img in self.images])

        self.normalization_method = normalization_method

        # Get dictionary of contrast_name: contrast_id
        self.contrast_dict = {
            contrast_name: contrast_id
            for contrast_id, contrast_name in enumerate(self.contrasts)
        }

    def _get_file_paths(self):
        fpaths, site_ids = [], []
        images = []
        for site_id, session_dir in enumerate(self.session_dirs):
            # Get first img-* and sort by self.contrasts
            img_dirs = []
            [
                img_dirs.extend(
                    glob(
                        os.path.join(
                            self.dataset_dir, self.mode, session_dir, f"img-{contrast}"
                        )
                    )
                )
                for contrast in self.contrasts
            ]
            img_dirs = sorted(
                img_dirs,
                key=lambda x: self.contrasts.index(os.path.basename(x).split("-")[1])
                if os.path.basename(x).split("-")[1] in self.contrasts
                else float("inf"),
            )
            first_img_dir = img_dirs[0]
            for orientation in self.orientations:
                first_img_paths = sorted(
                    glob(os.path.join(first_img_dir, f"*{orientation.upper()}*nii.gz"))
                )
                fpaths += first_img_paths
                site_ids += [site_id] * len(first_img_paths)
                images += [img_dirs] * len(first_img_paths)

        # Turn into NumPy arrays
        fpaths = np.array(fpaths, dtype=str)
        site_ids = np.array(site_ids, dtype=int)

        return fpaths, site_ids, images

    def __len__(self):
        return len(self.first_img_paths)

    def __getitem__(self, idx: int):
        if self.sampler_gives_contrast:
            shared_contrast = idx[1]
            idx = idx[0]

        image_dicts = []
        exists = np.zeros(self.n_contrasts, dtype=int)
        for contrast_id in range(self.n_contrasts):
            first_image_path = self.first_img_paths[idx]

            # Get img-* part
            first_image_name = os.path.dirname(first_image_path)

            # Get new contrast
            new_image_dir = self.images[idx][0].replace(
                f"img-{self.contrasts[0]}", f"img-{self.contrasts[contrast_id]}"
            )

            # Does new_image_dir exist?
            if not os.path.exists(new_image_dir):
                new_image_dir = "NA"

            image_path = first_image_path.replace(first_image_name, new_image_dir)
            image = get_tensor_from_fpath(image_path, self.normalization_method)
            image_degrade = degradation_transform(image.unsqueeze(1)).squeeze(1)
            site_id = self.site_ids[idx]
            image_dict = {
                "image": image,
                "image_degrade": image_degrade,
                "site_id": site_id,
                "contrast_id": contrast_id,
                "contrast_name": self.contrasts[contrast_id],
                "image_path": image_path,
                "exists": 0 if image[0, 0, 0] > 0.9999 else 1,
            }

            if self.sampler_gives_contrast:
                image_dict["shared_contrast"] = shared_contrast
                image_dict["shared_contrast_id"] = self.contrast_dict[shared_contrast]

            # If with_params, attach acq_params.json to image_dict
            if self.with_params:
                acq_params_path = os.path.join(
                    os.path.dirname(image_path), "acq_params.json"
                )
                if os.path.exists(acq_params_path):
                    with open(acq_params_path, "r") as f:
                        acq_params = json.load(f)

                    # If PulseSequenceType not defined, throw an error
                    if "PulseSequenceType" not in acq_params:
                        raise ValueError(
                            f"PulseSequenceType not found in {acq_params_path}"
                        )
                    pulse_seq_type = acq_params.get("PulseSequenceType", -1)
                    pulse_seq_type_dict = {
                        "MPRAGE": 0,
                        "SE": 1,
                        "GRE": 2,
                        "IR-SE": 3,
                    }
                    image_dict["PulseSequenceType"] = pulse_seq_type_dict.get(
                        pulse_seq_type, -1
                    )
                    image_dict["InversionTime"] = acq_params.get("InversionTime", -1)
                    image_dict["RepetitionTime"] = acq_params.get("RepetitionTime", -1)
                    image_dict["EchoTime"] = acq_params.get("EchoTime", -1)
                    image_dict["FlipAngle"] = acq_params.get("FlipAngle", -1)
                    image_dict["MagneticFieldStrength"] = acq_params.get(
                        "MagneticFieldStrength", -1
                    )
                else:
                    image_dict["PulseSequenceType"] = -1
                    image_dict["InversionTime"] = -1
                    image_dict["RepetitionTime"] = -1
                    image_dict["EchoTime"] = -1
                    image_dict["FlipAngle"] = -1
                    image_dict["MagneticFieldStrength"] = -1

            image_dicts.append(image_dict)
            exists[contrast_id] = image_dict["exists"]

        return background_removal(image_dicts, list(range(self.n_contrasts)))

    def get_contrast_map(self):
        # Return dictionary of indices with the given contrast
        contrast_map = defaultdict(list)
        for idx in range(len(self.first_img_paths)):
            for contrast_id in range(self.n_contrasts):
                contrast_name = self.contrasts[contrast_id]
                first_image_path = self.first_img_paths[idx]

                # Get img-* part
                first_image_name = os.path.dirname(first_image_path)

                # Get new contrast
                if contrast_id > len(self.images[idx]) - 1:
                    new_image_dir = "NA"
                else:
                    new_image_dir = self.images[idx][contrast_id]

                image_path = first_image_path.replace(first_image_name, new_image_dir)

                # Does it exist?
                if os.path.exists(image_path):
                    contrast_map[contrast_name].append(idx)

        return contrast_map


class SubsetSampler(Sampler):
    def __init__(self, indices):
        self.indices = indices

    def __iter__(self):
        return iter(self.indices)

    def __len__(self):
        return len(self.indices)


class SharedContrastBatchSampler(BatchSampler):
    def __init__(self, dataset, batch_size, seed=None, shuffle=True):
        self.dataset = dataset
        self.batch_size = batch_size
        self.contrast_groups = self._create_contrast_groups()

        # If seed is not None, create generators
        if seed is not None:
            self.generators = {
                contrast: torch.Generator().manual_seed(seed)
                for contrast in self.contrast_groups.keys()
            }
            random.seed(seed)
        else:
            self.generators = {
                contrast: torch.Generator() for contrast in self.contrast_groups.keys()
            }

        # Create a SubsetRandomSampler for each contrast
        if shuffle:
            self.samplers = {
                contrast: SubsetRandomSampler(
                    indices, generator=self.generators[contrast]
                )
                for contrast, indices in self.contrast_groups.items()
            }
        else:
            self.samplers = {
                contrast: SubsetSampler(indices)
                for contrast, indices in self.contrast_groups.items()
            }

    def _create_contrast_groups(self):
        contrast_groups = self.dataset.get_contrast_map()
        return contrast_groups

    def __iter__(self):
        contrast_keys = list(self.samplers.keys())
        iterators = {k: iter(s) for k, s in self.samplers.items()}
        for _ in range(len(self)):
            contrast = random.choice(contrast_keys)
            try:
                batch_indices = list(islice(iterators[contrast], self.batch_size))
                if len(batch_indices) < self.batch_size:
                    raise StopIteration
            except StopIteration:
                # Refresh iterator if exhausted
                iterators[contrast] = iter(self.samplers[contrast])
                batch_indices = list(islice(iterators[contrast], self.batch_size))

            yield list(zip(batch_indices, [contrast] * self.batch_size))

    def __len__(self):
        return len(self.dataset) // self.batch_size
    

class PairedSliceDataset(Dataset):
    """Wraps ContrastDataset: item idx -> (slice idx, another slice of the same session).

    Sessions are identified by their list of contrast directories (ContrastDataset.images),
    so the partner can come from any slice/orientation of the same scans. torch.randint is
    used because DataLoader reseeds torch (not numpy) in each worker.
    """

    def __init__(self, base):
        self.base = base
        groups = defaultdict(list)
        for i in range(len(base)):
            groups[tuple(base.images[i])].append(i)
        self.partners = [groups[tuple(base.images[i])] for i in range(len(base))]
        self.position = {i: k for g in groups.values() for k, i in enumerate(g)}

    def __len__(self):
        return len(self.base)

    def __getattr__(self, name):                           # n_contrasts, contrasts, ... from the base
        if name == "base":
            raise AttributeError(name)
        return getattr(self.base, name)

    def __getitem__(self, idx):
        cands = self.partners[idx]
        j = idx
        if len(cands) > 1:                                 # uniform over the other slices
            k = int(torch.randint(len(cands) - 1, (1,)))
            j = cands[k + 1 if k >= self.position[idx] else k]
        return self.base[idx], self.base[j]


# =========================================================================================
# CSV-driven, on-the-fly slicing from 3D volumes (no pre-sliced 2D NIfTIs needed)
#
#   CSV columns: subject,session,suffix,img_path,json_path
#   The suffix (e.g. "T1w") is the contrast name; json_path may be blank.
#
#   sessions = sessions_from_csv("train.csv")
#   ds = VolumeSliceDataset(sessions, ["T1w", "T2w", "PDw", "FLAIR"], with_params=True,
#                           sampler_gives_contrast=True, slices_per_item=2)
#   loader = DataLoader(ds, batch_sampler=SharedContrastBatchSampler(ds, 8), num_workers=8)
#
# Items match ContrastDataset (list of per-contrast dicts after background removal);
# slices_per_item=2 returns a pair from the same session, replacing PairedSliceDataset.
# Assumes all contrasts of a session are co-registered on the same voxel grid.
# =========================================================================================

# Axis of the RAS-canonical volume that is held fixed for each orientation.
AXIS = {"sagittal": 0, "coronal": 1, "axial": 2}
PULSE_SEQ = {"MPRAGE": 0, "SE": 1, "GRE": 2, "IR-SE": 3}
PARAM_KEYS = ("InversionTime", "RepetitionTime", "EchoTime", "FlipAngle",
              "MagneticFieldStrength")


class Session:
    def __init__(self, key, images, params):
        self.key = key            # "<subject>_<session>"
        self.images = images      # contrast -> volume path
        self.params = params      # contrast -> parsed acq-params dict or None


def _read_params(json_path):
    with open(json_path) as f:
        p = json.load(f)
    if "PulseSequenceType" not in p:
        raise ValueError(f"PulseSequenceType not found in {json_path}")
    return p


def params_to_fields(p):
    if p is None:
        return {"PulseSequenceType": -1, **{k: -1 for k in PARAM_KEYS}}
    return {"PulseSequenceType": PULSE_SEQ.get(p["PulseSequenceType"], -1),
            **{k: p.get(k, -1) for k in PARAM_KEYS}}


def sessions_from_csv(csv_path):
    """Build sessions from a CSV with columns subject,session,suffix,img_path,json_path.

    JSONs are parsed once here, not per item.
    """
    df = pd.read_csv(csv_path, dtype=str, keep_default_na=False)
    missing = {"subject", "session", "suffix", "img_path", "json_path"} - set(df.columns)
    if missing:
        raise ValueError(f"{csv_path} is missing columns: {sorted(missing)}")

    # Plain dicts, filled only after every check passes (no half-registered sessions).
    images, params = {}, {}
    for line, row in enumerate(df.to_dict("records"), start=2):
        row = {k: v.strip() for k, v in row.items()}
        contrast = row["suffix"]
        key = f"{row['subject']}_{row['session']}"
        if contrast in images.get(key, {}):
            raise ValueError(f"line {line}: duplicate {contrast} for {key} "
                             f"({images[key][contrast]} and {row['img_path']})")
        acq = _read_params(row["json_path"]) if row["json_path"] else None
        images.setdefault(key, {})[contrast] = row["img_path"]
        params.setdefault(key, {})[contrast] = acq

    return [Session(k, images[k], params[k]) for k in sorted(images)]


def load_volume(path):
    """Full 3D float32 array in RAS-canonical orientation. .npy is assumed already canonical."""
    if path.endswith(".npy"):
        return np.load(path, mmap_mode="r")
    img = nib.as_closest_canonical(nib.load(path))
    return np.squeeze(img.get_fdata(dtype=np.float32))


def take_slice(vol, axis, k):
    # .T matches the .transpose([1, 0]) in get_tensor_from_fpath -- verify against an old slice.
    return np.ascontiguousarray(np.take(vol, k, axis=axis).T, dtype=np.float32)


def normalize(image, method):
    if method == "wm":
        return image / 2.0
    if method in (None, "none"):
        return image
    p99 = np.percentile(image, 99.99)
    return np.clip(image / (p99 + 1e-5), 0.0, 5.0).astype(np.float32)


def foreground_slices(vol, axis, min_frac):
    """Slice indices along `axis` whose foreground fraction is >= min_frac."""
    other = tuple(a for a in range(3) if a != axis)
    frac = (np.asarray(vol) > 1e-8).mean(axis=other)
    idx = np.flatnonzero(frac >= min_frac)
    return idx if idx.size else np.arange(vol.shape[axis])


def _randint(n, generator=None):
    # torch RNG: DataLoader reseeds torch (not numpy) in each worker.
    return int(torch.randint(n, (1,), generator=generator))


class VolumeSliceDataset(Dataset):
    """One item = one session; slices are drawn at random from its volumes on each call.

    contrasts         : suffixes to use, in contrast_id order (keep fixed across train/inference).
    slices_per_item   : 1 -> list of per-contrast dicts; 2+ -> tuple of such lists from the same
                        session (distinct orientation/slice picks), so volumes load once.
    items_per_session : epoch length multiplier (len = n_sessions * items_per_session).
    min_foreground    : skip near-empty edge slices (fraction of in-plane voxels > 0).
    seed              : if set, item idx always gets the same slices (seed + idx), e.g. for
                        validation; None draws new slices on every call (training).
    """

    def __init__(self, sessions, contrasts, orientations=("axial", "coronal", "sagittal"),
                 normalization_method="01", with_params=False, sampler_gives_contrast=False,
                 slices_per_item=1, items_per_session=1, min_foreground=0.05, seed=None):
        self.sessions = [s for s in sessions if any(c in s.images for c in contrasts)]
        self.contrasts = list(contrasts)
        self.contrast_dict = {c: i for i, c in enumerate(self.contrasts)}
        self.n_contrasts = len(self.contrasts)
        self.orientations = [o.lower() for o in orientations]
        self.normalization_method = normalization_method
        self.with_params = with_params
        self.sampler_gives_contrast = sampler_gives_contrast
        self.slices_per_item = slices_per_item
        self.items_per_session = items_per_session
        self.min_foreground = min_foreground
        self.seed = seed

    def __len__(self):
        return len(self.sessions) * self.items_per_session

    def get_contrast_map(self):
        """contrast -> item indices whose session actually has that contrast."""
        contrast_map = defaultdict(list)
        for idx in range(len(self)):
            for c in self.sessions[idx % len(self.sessions)].images:
                if c in self.contrast_dict:
                    contrast_map[c].append(idx)
        return contrast_map

    def __getitem__(self, idx):
        shared_contrast = None
        if self.sampler_gives_contrast:
            idx, shared_contrast = idx
        s = self.sessions[idx % len(self.sessions)]
        vols = {c: load_volume(p) for c, p in s.images.items() if c in self.contrast_dict}
        shapes = {v.shape for v in vols.values()}
        if len(shapes) != 1:
            raise ValueError(f"{s.key}: contrasts are on different grids {shapes}")
        ref = vols[next(c for c in self.contrasts if c in vols)]

        gen = None if self.seed is None else torch.Generator().manual_seed(self.seed + idx)
        valid, picks = {}, []
        for _ in range(10 * self.slices_per_item):          # distinct (orientation, slice)
            o = self.orientations[_randint(len(self.orientations), gen)]
            if o not in valid:
                valid[o] = foreground_slices(ref, AXIS[o], self.min_foreground)
            pick = (o, int(valid[o][_randint(len(valid[o]), gen)]))
            if pick not in picks:
                picks.append(pick)
            if len(picks) == self.slices_per_item:
                break
        while len(picks) < self.slices_per_item:            # tiny volumes: allow repeats
            picks.append(picks[-1])

        out = [self._make_slice(s, vols, o, k, shared_contrast) for o, k in picks]
        return out[0] if self.slices_per_item == 1 else tuple(out)

    def _make_slice(self, s, vols, orientation, k, shared_contrast):
        image_dicts = []
        for contrast_id, c in enumerate(self.contrasts):
            if c in vols:
                arr = normalize(take_slice(vols[c], AXIS[orientation], k),
                                self.normalization_method)
                image, exists = default_transform(torch.from_numpy(arr)[None]), 1
            else:
                image, exists = torch.ones([1, 224, 224]), 0
            image_dict = {
                "image": image,
                "image_degrade": degradation_transform(image.unsqueeze(1)).squeeze(1),
                "contrast_id": contrast_id,
                "contrast_name": c,
                "image_path": f"{s.images.get(c, 'NA')}#{orientation}={k}",
                "exists": exists,
            }
            if shared_contrast is not None:
                image_dict["shared_contrast"] = shared_contrast
                image_dict["shared_contrast_id"] = self.contrast_dict[shared_contrast]
            if self.with_params:
                image_dict.update(params_to_fields(s.params.get(c)))
            image_dicts.append(image_dict)
        return background_removal(image_dicts, list(range(self.n_contrasts)))