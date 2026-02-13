#!/usr/bin/env python3
"""
Test inference against a running TorchServe instance.

Sends a sample request to a deployed model and prints the response.
Useful for verifying that the deployment pipeline is working end-to-end.

Usage:
    python scripts/test_inference.py --model resnet50 --input cat.jpg
    python scripts/test_inference.py --model resnet50 --input cat.jpg --url http://localhost:8080
    python scripts/test_inference.py --help
"""

import argparse
import json
import logging
import sys
from pathlib import Path

import requests

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)


def check_server(inference_url: str) -> bool:
    """Check if TorchServe is running."""
    try:
        resp = requests.get(f"{inference_url}/ping", timeout=5)
        return resp.status_code == 200
    except requests.ConnectionError:
        return False


def run_inference(
    model_name: str,
    input_path: str,
    inference_url: str = "http://localhost:8080",
) -> None:
    """Send an inference request and print the result."""
    if not check_server(inference_url):
        logger.error(
            "TorchServe is not running at %s. Start it with: python scripts/serve.py",
            inference_url,
        )
        sys.exit(1)

    path = Path(input_path)
    if not path.is_file():
        logger.error("Input file not found: %s", input_path)
        sys.exit(1)

    # Determine content type from extension
    ext_to_mime = {
        ".jpg": "image/jpeg",
        ".jpeg": "image/jpeg",
        ".png": "image/png",
        ".txt": "text/plain",
        ".json": "application/json",
    }
    content_type = ext_to_mime.get(path.suffix.lower(), "application/octet-stream")

    url = f"{inference_url}/predictions/{model_name}"
    logger.info("Sending %s to %s", path.name, url)

    with open(path, "rb") as f:
        data = f.read()

    resp = requests.post(
        url,
        data=data,
        headers={"Content-Type": content_type},
        timeout=30,
    )

    if resp.status_code != 200:
        logger.error("Inference failed (HTTP %d): %s", resp.status_code, resp.text)
        sys.exit(1)

    try:
        result = resp.json()
        print(json.dumps(result, indent=2))
    except json.JSONDecodeError:
        print(resp.text)

    logger.info("Inference completed successfully")


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--model",
        type=str,
        required=True,
        help="Name of the registered model",
    )
    parser.add_argument(
        "--input",
        type=str,
        required=True,
        help="Path to the input file (image, text, etc.)",
    )
    parser.add_argument(
        "--url",
        type=str,
        default="http://localhost:8080",
        help="TorchServe inference URL (default: http://localhost:8080)",
    )

    args = parser.parse_args()
    run_inference(args.model, args.input, args.url)


if __name__ == "__main__":
    main()
