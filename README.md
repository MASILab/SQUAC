# SQUAC - Synthetic QUantitative imaging with Acquisition Conditioning

<img width="1058" height="595" alt="github_graphic" src="https://github.com/user-attachments/assets/9378f9b2-8ec8-4e9f-a81d-ac278e887d58" />

SQUAC is a model that estimates quantitative T1, T2*, and PD parameters from
conventional structural MRI - without the need for pulse sequence parameters!

## Installation

You can clone this repository and install in a virtual environment using `uv`:

```bash
uv venv --python 3.12
uv pip install .
```

Alternatively, you can use the container without any installation (see below).

## Usage

You can run inference on any registered set of structural MRI images.
We recommend that you have the following preprocessing:
1. Super-resolution on highly anisotropic images (see [ECLARE](github.com/sremedios/eclare))
2. N4 bias field correction (see [ANTs](https://github.com/ANTsX/ANTs/wiki/N4BiasFieldCorrection))
3. Rigid registration of all images to T1-weighted image or another image within the session
4. Registration of all images to MNI space (specifically, the MNI152NLin2009cSym template)
5. Skull-stripping of all images (see [SynthStrip](https://github.com/uncbiag/SynthStrip))

At the minimum, you must register all images together and to MNI space.
Accurate registration between the MRI contrasts within a session is critical.

We provide two models: one that requires acquisition parameters (SQUAC-Explicit) and
one that does not (SQUAC-θ). The models and configs are provided in `models/`. 

### SQUAC-θ (recommended)

Run inference on any set of structural MRI:

```bash
squac-inference \
    --in-path /path/to/sub-01_T1w.nii.gz \
    --in-path /path/to/sub-01_T2w.nii.gz \
    --in-path /path/to/sub-01_FLAIR.nii.gz \
    --config models/squac-theta/config.yaml \
    --fusion-model models/fusion/fusion.pt \
    --model models/squac-theta/best_generator.pt \
    --model-type theta_cyclegan \
    --out-prefix /path/to/output/sub-01 \
    --device cuda:0
```

The outputs should be written to `/path/to/output/sub-01_T1map.nii.gz`, 
`/path/to/output/sub-01_T2starmap.nii.gz`, and `/path/to/output/sub-01_PDmap.nii.gz`.

### SQUAC-Explicit

To use SQUAC-Explicit, you must provide the acquisition parameters as a JSON file.
For a T1-weighted GRE, image, for example:

```json
{
    "PulseSequenceType": "GRE",
    "RepetitionTime": 0.97653,
    "EchoTime": 0.01312,
    "FlipAngle": 12.0,
    "MagneticFieldStrength": 3
}
```

You must define the following:

| PulseSequenceType | InversionTime | RepetitionTime | EchoTime | FlipAngle | MagneticFieldStrength |
|-------------------|---------------|----------------|----------|-----------|-----------------------|
| MPRAGE            | Yes           | Yes            | Yes      | Yes       | Yes                   |
| IR-SE             | Yes           | Yes            | Yes      | No        | Yes                   |
| SE                | No            | Yes            | Yes      | No        | Yes                   |
| GRE               | No            | Yes            | Yes      | Yes       | Yes                   |

To run inference:

```bash
squac-inference \
    --in-path /path/to/sub-01_T1w.nii.gz \
    --acq-params /path/to/sub-01_T1w_acq_params.json \
    --in-path /path/to/sub-01_T2w.nii.gz \
    --acq-params /path/to/sub-01_T2w_acq_params.json \
    --in-path /path/to/sub-01_FLAIR.nii.gz \
    --acq-params /path/to/sub-01_FLAIR_acq_params.json \
    --config models/squac-theta/config.yaml \
    --fusion-model /path/to/fusion.pt \
    --out-prefix /path/to/output/sub-01
```

The outputs should be written to `/path/to/output/sub-01_T1map.nii.gz`, 
`/path/to/output/sub-01_T2starmap.nii.gz`, and `/path/to/output/sub-01_PDmap.nii.gz`.

## Training your own model

To train a model, you will need to slice your data ahead of time into 2D slices.
The data should be organized as follows:

```
data/
├── train/
│   ├── sub-01/
│   │   ├── img-T1w/
|   |   │   ├── AXIAL_SLICE001.nii.gz
|   |   │   ├── AXIAL_SLICE002.nii.gz
|   |   │   ├── AXIAL_SLICE003.nii.gz
|   |   │   ├── ...
|   |   │   ├── CORONAL_SLICE001.nii.gz
|   |   │   ├── CORONAL_SLICE002.nii.gz
|   |   │   ├── CORONAL_SLICE003.nii.gz
|   |   │   ├── ...
|   |   |   ├── SAGITTAL_SLICE001.nii.gz
|   |   |   ├── SAGITTAL_SLICE002.nii.gz
|   |   |   ├── SAGITTAL_SLICE003.nii.gz
|   |   |   └── ...
│   │   ├── img-T2w/
│   │   └── img-FLAIR/
│   └── sub-02/
│       ├── img-T1w/
│       └── img-T2w/
├── valid/
│   ├── sub-01/
│   │   ├── img-T1w/
│   │   ├── img-T2w/
│   │   └── img-FLAIR/
│   └── sub-02/
│       ├── img-T1w/
│       └── img-T2w/
```

The data for the quantitative reference dataset should be similar, with `T1map`, 
`T2starmap`, and `PDmap` instead of the structural images.

Training is done with the `squac-train` command. For example, to train a SQUAC-θ model:

```bash
squac-train \
    --model theta_cyclegan \
    --config theta_cyclegan.yaml
```

## Container

We also provide a containerized version of the code at [this link](https://doi.org/10.5281/zenodo.25073136).

To use the container, you can run the following command:

```bash
apptainer exec \
    --nv \
    -e \
    --contain \
    -B /path/to/data:/path/to/data \
    squac_v0.1.0.sif \
    squac-inference \
        --in-path /path/to/sub-01_T1w.nii.gz \
        --in-path /path/to/sub-01_T2w.nii.gz \
        --in-path /path/to/sub-01_FLAIR.nii.gz \
        --config /app/models/squac-theta/config.yaml \
        --fusion-model /app/models/fusion/fusion.pt \
        --model /app/models/squac-theta/best_generator.pt \
        --model-type theta_cyclegan \
        --out-prefix /path/to/output/sub-01 \
        --device cuda:0
```

## References

If you use this code in your research, please cite the following:

> Adam M. Saunders, Aravind R. Krishnan, Gaurav Rudravaram, Nicholas Wolf, Lianrui Zuo,
Tonia S. Rex, and Bennett A. Landman. "Synthetic quantitative MRI using a generative
adversarial network with multi-contrast fusion." Submitted to Medical Imaging with Deep 
Learning, 2027.

## License

This code is made available under the MIT License. This repository makes use of code
from [HACA3](https://github.com/lianruizuo/haca3) under the Apache License 2.0. 
See [LICENSE](LICENSE) for more details.
