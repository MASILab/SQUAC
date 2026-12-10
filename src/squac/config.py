from dataclasses import dataclass, field, asdict
from typing import List, Dict, Literal, Optional
import os
import yaml

DATASET_TYPES = ("sliced", "volume")


def _dataset_kwargs(data):
    """Dataset-type options from the YAML `data:` section (defaults keep the sliced loader).

    sliced : dataset_path/<mode>/<session>/img-<contrast>/*.nii.gz   (ContrastDataset)
    volume : dataset_path/<mode>.csv with subject,session,suffix,img_path,json_path
             (VolumeSliceDataset; slices are drawn from the 3D volumes on the fly)
    """
    dataset_type = data.get("dataset_type", "sliced")
    if dataset_type not in DATASET_TYPES:
        raise ValueError(f"data.dataset_type must be one of {DATASET_TYPES}, got {dataset_type!r}")
    return dict(
        dataset_type=dataset_type,
        items_per_session=int(data.get("items_per_session", 1)),
        min_foreground=float(data.get("min_foreground", 0.05)),
    )


def _quant_dataset_type(data):
    t = data.get("quant_dataset_type", None)
    if t is not None and t not in DATASET_TYPES:
        raise ValueError(f"data.quant_dataset_type must be one of {DATASET_TYPES}, got {t!r}")
    return t


def dataset_csv(config, mode):
    """CSV for a split when dataset_type == "volume", e.g. <dataset_path>/train.csv."""
    return os.path.join(config.dataset_path, f"{mode}.csv")


@dataclass
class Config:
    project_name: str
    run_name: str
    dataset_path: str
    output_dir: str
    contrasts: List[str] = field(default_factory=lambda: ["T1w", "T2w", "FLAIR"])
    reconstruct: List[str] = field(default_factory=lambda: ["T1w", "T2w", "FLAIR"])
    orientations: List[str] = field(
        default_factory=lambda: ["axial", "coronal", "sagittal"]
    )
    normalization_method: str = "01"
    dataset_type: Literal["sliced", "volume"] = "sliced"
    items_per_session: int = 1      # volume only: epoch length = n_sessions * items_per_session
    min_foreground: float = 0.05    # volume only: skip slices with less foreground than this
    model: str = "unet"
    model_options: Dict = field(
        default_factory=lambda: {
            "in_ch": 1,
            "out_ch": 1,
            "base_ch": 16,
            "num_lvs": 4,
            "final_act": "relu",
        }
    )
    batch_size: int = 18
    learning_rate: float = 1e-4
    num_epochs: int = 100
    seed: int = 42
    losses: List[str] = field(
        default_factory=lambda: [
            "recon_mse",
            "cross_recon_mse",
            "relu_loss",
            "contrastive_loss",
        ]
    )
    loss_weights: List[float] = field(default_factory=lambda: [1.0, 1.0, 0.1, 0.1])
    optimizer: str = "adam"
    device: str = "cuda"
    validation_patience: int = 10
    validate_every_n_batches: int = 1000
    save_every_n_epochs: int = 10
    patchifier_options: Dict = field(default_factory=lambda: {"in_ch": 3, "out_ch": 128})
    wandb_mode: Literal["online", "offline", "disabled"] = "online"
    notes: str = ""
    resume_warmup_steps: int = 0

    @staticmethod
    def from_yaml(config_file_path):
        with open(config_file_path, "r") as f:
            config = yaml.safe_load(f)
        return Config(
            project_name=config["project_name"],
            run_name=config.get("run_name", None),
            dataset_path=config["data"]["dataset_path"],
            contrasts=config["data"]["contrasts"],
            reconstruct=config["data"].get("reconstruct", config["data"]["contrasts"]),
            orientations=config["data"]["orientations"],
            normalization_method=config["data"]["normalization_method"],
            **_dataset_kwargs(config["data"]),
            model=config["model"]["name"],
            model_options=config["model"]["options"],
            batch_size=config["training"]["batch_size"],
            learning_rate=config["training"]["learning_rate"],
            num_epochs=config["training"]["num_epochs"],
            seed=config["training"]["seed"],
            losses=config["training"]["losses"],
            loss_weights=config["training"]["loss_weights"],
            optimizer=config["training"]["optimizer"],
            output_dir=config["training"]["output_dir"],
            device=config["training"]["device"],
            validation_patience=config["training"]["validation_patience"],
            validate_every_n_batches=config["training"]["validate_every_n_batches"],
            save_every_n_epochs=config["training"].get("save_every_n_epochs", 10),
            wandb_mode=config["training"]["wandb_mode"],
            patchifier_options=config["training"]["patchifier_options"],
            notes=config.get("notes", None),
            resume_warmup_steps=config["training"].get("resume_warmup_steps", 0)
        )


@dataclass
class GANConfig:
    project_name: str
    run_name: str
    dataset_path: str
    output_dir: str
    contrasts: List[str] = field(default_factory=lambda: ["T1w", "T2w", "FLAIR"])
    reconstruct: List[str] = field(default_factory=lambda: ["T1w", "T2w", "FLAIR"])
    orientations: List[str] = field(
        default_factory=lambda: ["axial", "coronal", "sagittal"]
    )
    normalization_method: str = "01"
    dataset_type: Literal["sliced", "volume"] = "sliced"
    items_per_session: int = 1      # volume only: epoch length = n_sessions * items_per_session
    min_foreground: float = 0.05    # volume only: skip slices with less foreground than this
    generator: str = "unet"
    generator_options: Dict = field(
        default_factory=lambda: {
            "in_ch": 1,
            "out_ch": 3,
            "base_ch": 16,
            "num_lvs": 4,
            "final_act": "relu",
            "out_ranges": [[0, 5], [0, 0.2], [0, None]],
            "upsample": "bilinear",
        }
    )
    discriminator: str = "patch_classifier"
    discriminator_options: Dict = field(
        default_factory=lambda: {"in_ch": 3, "n_layers": 3, "num_filters": 64}
    )
    discriminator_learning_rate: float = 2e-4
    batch_size: int = 18
    learning_rate: float = 1e-4
    num_epochs: int = 100
    seed: int = 42
    losses: List[str] = field(
        default_factory=lambda: ["discriminator", "generator", "cycle"]
    )
    loss_weights: List[float] = field(default_factory=lambda: [1.0, 1.0, 1.0])
    optimizer: str = "adam"
    device: str = "cuda"
    validation_patience: int = 10
    validate_every_n_batches: int = 1000
    save_every_n_epochs: int = 10
    wandb_mode: Literal["online", "offline", "disabled"] = "online"
    notes: str = ""
    contrast_dropout: float = 0.0
    quant_dataset_path: Optional[str] = (
        None  # Unpaired quantitative T1/T2/PD slices (flow models)
    )
    quant_dataset_type: Optional[Literal["sliced", "volume"]] = None  # None: same as dataset_type
    quant_contrasts: List[str] = field(
        default_factory=lambda: ["T1map", "T2map", "PDmap"]
    )
    quant_scales: List[float] = field(default_factory=lambda: [5.0, 0.2, 1.0])
    quant_units: List[float] = field(default_factory=lambda: [1.0, 1.0, 1.0])
    resume: Optional[str] = None
    resume_warmup_steps: int = 0

    @staticmethod
    def from_yaml(config_file_path):
        with open(config_file_path, "r") as f:
            config = yaml.safe_load(f)
        return GANConfig(
            project_name=config["project_name"],
            run_name=config.get("run_name", None),
            dataset_path=config["data"]["dataset_path"],
            contrasts=config["data"]["contrasts"],
            reconstruct=config["data"].get("reconstruct", config["data"]["contrasts"]),
            orientations=config["data"]["orientations"],
            normalization_method=config["data"]["normalization_method"],
            **_dataset_kwargs(config["data"]),
            quant_dataset_path=config["data"].get("quant_dataset_path", None),
            quant_dataset_type=_quant_dataset_type(config["data"]),
            quant_contrasts=config["data"].get(
                "quant_contrasts", ["T1map", "T2map", "PDmap"]
            ),
            quant_scales=config["data"].get("quant_scales", [5.0, 0.2, 1.0]),
            quant_units=config["data"].get("quant_units", [1.0, 1.0, 1.0]),
            discriminator_learning_rate=config["training"].get(
                "discriminator_learning_rate", 2e-4
            ),
            generator=config["model"]["generator"]["name"],
            generator_options=config["model"]["generator"]["options"],
            discriminator=config["model"]["discriminator"]["name"],
            discriminator_options=config["model"]["discriminator"]["options"],
            batch_size=config["training"]["batch_size"],
            learning_rate=config["training"]["learning_rate"],
            num_epochs=config["training"]["num_epochs"],
            seed=config["training"]["seed"],
            losses=config["training"]["losses"],
            loss_weights=config["training"]["loss_weights"],
            optimizer=config["training"]["optimizer"],
            output_dir=config["training"]["output_dir"],
            device=config["training"]["device"],
            validation_patience=config["training"]["validation_patience"],
            validate_every_n_batches=config["training"]["validate_every_n_batches"],
            save_every_n_epochs=config["training"].get("save_every_n_epochs", 10),
            wandb_mode=config["training"]["wandb_mode"],
            notes=config.get("notes", None),
            contrast_dropout=config["training"].get("contrast_dropout", 0.0),
            resume=config["training"].get("resume", None),
            resume_warmup_steps=config["training"].get("resume_warmup_steps", 0)
        )


@dataclass
class CycleGANConfig(GANConfig):
    """GANConfig + the second generator F (maps -> image) and image discriminator D_X."""

    f_generator: str = "unet"
    f_generator_options: Dict = field(
        default_factory=lambda: {
            "in_ch": 3,               # T1, T2, PD
            "out_ch": 1,              # one weighted image
            "conditional_ch": 14,     # acquisition encoding (same as G)
            "num_lvs": 4,
            "base_ch": 16,
            "final_act": "relu",      # normalized images are >= 0
        }
    )
    image_discriminator: str = "patch_classifier"
    # in_ch here = channels actually given to the network: image channels from the YAML
    # plus the acquisition-conditioning channels, added by from_yaml
    image_discriminator_options: Dict = field(
        default_factory=lambda: {"in_ch": 1 + 14, "n_layers": 3, "num_filters": 64}
    )
    # F = N(physics(y, theta)) + learned residual, instead of a fully learned F
    f_physics_residual: bool = False

    @staticmethod
    def from_yaml(config_file_path):
        base = GANConfig.from_yaml(config_file_path)
        with open(config_file_path, "r") as f:
            config = yaml.safe_load(f)
        model = config["model"]
        defaults = CycleGANConfig.__dataclass_fields__

        f_gen = model.get("f_generator", {})
        f_options = dict(f_gen.get("options", defaults["f_generator_options"].default_factory()))
        cond_ch = f_options.get("conditional_ch", 14)

        d_x = model.get("image_discriminator", {})
        d_x_options = dict(d_x.get("options", {"in_ch": 1, "n_layers": 3, "num_filters": 64}))
        # YAML in_ch = image channels (1); D_X also sees the acquisition encoding
        d_x_options["in_ch"] = d_x_options.get("in_ch", 1) + cond_ch

        return CycleGANConfig(
            **asdict(base),
            f_generator=f_gen.get("name", "unet"),
            f_generator_options=f_options,
            image_discriminator=d_x.get("name", "patch_classifier"),
            image_discriminator_options=d_x_options,
            f_physics_residual=bool(model.get("f_physics_residual", False)),
        )
        

@dataclass
class ThetaCycleGANConfig(CycleGANConfig):
    """CycleGANConfig with a learned contrast code θ instead of acquisition metadata."""

    theta_dim: int = 2
    theta_encoder_options: Dict = field(default_factory=lambda: {"base_ch": 16, "num_lvs": 4})
    paired_slices: bool = True       # needed for theta_nce

    @staticmethod
    def from_yaml(config_file_path):
        base = CycleGANConfig.from_yaml(config_file_path)
        with open(config_file_path, "r") as f:
            config = yaml.safe_load(f)
        model = config["model"]
        theta = model.get("theta_encoder", {})
        d = int(theta.get("theta_dim", 2))

        kw = asdict(base)
        if kw["f_physics_residual"]:
            raise ValueError("ThetaCycleGAN has no physics: set f_physics_residual: false")
        # Both generators are conditioned on θ (size d), not on the 14-dim acquisition encoding
        kw["generator_options"] = {**kw["generator_options"], "cond_ch": d}
        kw["f_generator_options"] = {**kw["f_generator_options"], "conditional_ch": d}
        # D_X is unconditional: in_ch is exactly what the YAML says (image channels)
        d_x_yaml = model.get("image_discriminator", {}).get("options", {})
        kw["image_discriminator_options"] = {
            **kw["image_discriminator_options"],
            "in_ch": d_x_yaml.get("in_ch", 1),
        }
        return ThetaCycleGANConfig(
            **kw,
            theta_dim=d,
            theta_encoder_options=theta.get("options", {"base_ch": 16, "num_lvs": 4}),
            paired_slices=bool(model.get("paired_slices", True)),
        )