#!/usr/bin/env python3
"""
Create a TorchServe Model Archive (.mar) from model artifacts.

Wraps torch-model-archiver to package a model handler, weights, and
configuration into a deployable .mar file.

Usage:
    python scripts/archive_model.py --model-name resnet50 --serialized-file model.pt --handler image_classifier
    python scripts/archive_model.py --model-name resnet50 --serialized-file model.pt --handler image_classifier --extra-files index_to_name.json --config-file config/model-config.yaml
    python scripts/archive_model.py --help
"""

import argparse
import logging
import os
import subprocess
import sys

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--model-name",
        type=str,
        required=True,
        help="Name for the model archive (becomes the .mar filename)",
    )
    parser.add_argument(
        "--serialized-file",
        type=str,
        help="Path to the serialized model weights (.pt, .pth)",
    )
    parser.add_argument(
        "--model-file",
        type=str,
        help="Path to model architecture Python file (eager mode only)",
    )
    parser.add_argument(
        "--handler",
        type=str,
        required=True,
        help=(
            "Handler path or built-in name. Built-in options: "
            "image_classifier, text_classifier, object_detector, image_segmenter"
        ),
    )
    parser.add_argument(
        "--extra-files",
        type=str,
        help="Comma-separated list of extra files to include",
    )
    parser.add_argument(
        "--config-file",
        type=str,
        help="Path to model-config.yaml",
    )
    parser.add_argument(
        "--export-path",
        type=str,
        default="model_store",
        help="Directory to write the .mar file (default: model_store)",
    )
    parser.add_argument(
        "--version",
        type=str,
        default="1.0",
        help="Model version (default: 1.0)",
    )
    parser.add_argument(
        "-f", "--force",
        action="store_true",
        help="Overwrite existing .mar file",
    )

    args = parser.parse_args()

    # Ensure output directory exists
    os.makedirs(args.export_path, exist_ok=True)

    # Build torch-model-archiver command
    cmd = [
        sys.executable, "-m", "model_archiver",
        "--model-name", args.model_name,
        "--version", args.version,
        "--handler", args.handler,
        "--export-path", args.export_path,
    ]

    if args.serialized_file:
        cmd.extend(["--serialized-file", args.serialized_file])

    if args.model_file:
        cmd.extend(["--model-file", args.model_file])

    if args.extra_files:
        cmd.extend(["--extra-files", args.extra_files])

    if args.config_file:
        cmd.extend(["--config-file", args.config_file])

    if args.force:
        cmd.append("--force")

    logger.info("Running: %s", " ".join(cmd))

    result = subprocess.run(cmd, capture_output=True, text=True)

    if result.returncode != 0:
        logger.error("Archive creation failed:\n%s", result.stderr)
        sys.exit(1)

    mar_path = os.path.join(args.export_path, f"{args.model_name}.mar")
    if os.path.isfile(mar_path):
        size_mb = os.path.getsize(mar_path) / (1024 * 1024)
        logger.info("Model archive created: %s (%.1f MB)", mar_path, size_mb)
    else:
        logger.info("Archive created in %s", args.export_path)


if __name__ == "__main__":
    main()
