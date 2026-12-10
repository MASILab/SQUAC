from ..model import SynthModel, GANModel, CycleGANModel, ThetaCycleGANModel
import argparse


def main():
    parser = argparse.ArgumentParser(description="Train SQUAC.")
    parser.add_argument(
        "--config",
        type=str,
        required=True,
        help="Path to the YAML configuration file.",
    )
    parser.add_argument(
        "--model",
        type=str,
        choices=["gan", "synth", "cyclegan", "theta_cyclegan"],
    )
    args = parser.parse_args()

    # Initialize and train the model
    if args.model == "gan":
        model = GANModel(args.config)
    elif args.model == "synth":
        model = SynthModel(args.config)
    elif args.model == "cyclegan":
        model = CycleGANModel(args.config)
    elif args.model == "theta_cyclegan":
        model = ThetaCycleGANModel(args.config)
    else:
        raise ValueError("Invalid model type.")
    model.train()
