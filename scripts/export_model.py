#!/usr/bin/env python3
"""
Export a PyTorch model to TorchScript format for TorchServe deployment.

This script saves a model as a TorchScript archive (.pt) which can then be
packaged into a .mar file using the archive script.

Usage:
    python scripts/export_model.py --model resnet50 --output model.pt
    python scripts/export_model.py --model resnet18 --output model.pt --trace --input-shape 1,3,224,224
    python scripts/export_model.py --help
"""

import argparse
import logging
from pathlib import Path

import torch
import torchvision.models as models

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)

# Supported torchvision models for quick export
SUPPORTED_MODELS = {
    "resnet18": models.resnet18,
    "resnet50": models.resnet50,
    "resnet101": models.resnet101,
    "densenet161": models.densenet161,
    "vgg16": models.vgg16,
    "squeezenet1_1": models.squeezenet1_1,
    "mobilenet_v2": models.mobilenet_v2,
    "efficientnet_b0": models.efficientnet_b0,
}


def export_torchscript(
    model_name: str,
    output_path: str,
    pretrained: bool = True,
    use_trace: bool = False,
    input_shape: str = "1,3,224,224",
) -> None:
    """
    Export a torchvision model to TorchScript format.

    Args:
        model_name: Name of the torchvision model.
        output_path: Path to save the .pt file.
        pretrained: Whether to use pretrained weights.
        use_trace: If True, use torch.jit.trace instead of torch.jit.script.
        input_shape: Comma-separated input dimensions for tracing (e.g., '1,3,224,224').
    """
    if model_name not in SUPPORTED_MODELS:
        available = ", ".join(sorted(SUPPORTED_MODELS.keys()))
        raise ValueError(
            f"Unknown model '{model_name}'. Supported models: {available}"
        )

    logger.info("Loading %s (pretrained=%s)...", model_name, pretrained)
    weights = "DEFAULT" if pretrained else None
    model = SUPPORTED_MODELS[model_name](weights=weights)
    model.eval()

    if use_trace:
        dims = [int(d) for d in input_shape.split(",")]
        example_input = torch.randn(*dims)
        logger.info("Tracing model with input shape %s...", dims)
        scripted = torch.jit.trace(model, example_input)
    else:
        logger.info("Scripting model...")
        scripted = torch.jit.script(model)

    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    scripted.save(str(output))

    size_mb = output.stat().st_size / (1024 * 1024)
    logger.info("Model exported to %s (%.1f MB)", output, size_mb)


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--model",
        type=str,
        required=True,
        choices=sorted(SUPPORTED_MODELS.keys()),
        help="Torchvision model name to export",
    )
    parser.add_argument(
        "--output",
        type=str,
        default="model.pt",
        help="Output path for the TorchScript model (default: model.pt)",
    )
    parser.add_argument(
        "--no-pretrained",
        action="store_true",
        help="Export without pretrained weights (random init)",
    )
    parser.add_argument(
        "--trace",
        action="store_true",
        help="Use torch.jit.trace instead of torch.jit.script",
    )
    parser.add_argument(
        "--input-shape",
        type=str,
        default="1,3,224,224",
        help="Input tensor shape for tracing (default: 1,3,224,224)",
    )

    args = parser.parse_args()

    export_torchscript(
        model_name=args.model,
        output_path=args.output,
        pretrained=not args.no_pretrained,
        use_trace=args.trace,
        input_shape=args.input_shape,
    )


if __name__ == "__main__":
    main()
