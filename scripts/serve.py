#!/usr/bin/env python3
"""
Start TorchServe and register models for inference.

This script handles the full server lifecycle: starting TorchServe,
registering models from the model store, and optionally running
a health check.

Usage:
    python scripts/serve.py --model-store model_store
    python scripts/serve.py --model-store model_store --models resnet50=resnet50.mar
    python scripts/serve.py --model-store model_store --config config/config.properties
    python scripts/serve.py --help
"""

import argparse
import logging
import signal
import subprocess
import sys
import time

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)


def start_torchserve(args: argparse.Namespace) -> subprocess.Popen:
    """Start the TorchServe server as a subprocess."""
    cmd = [
        sys.executable, "-m", "torchserve",
        "--start",
        "--model-store", args.model_store,
    ]

    if args.models:
        cmd.extend(["--models", args.models])

    if args.config:
        cmd.extend(["--ts-config", args.config])

    if args.disable_token_auth:
        cmd.append("--disable-token-auth")

    if args.enable_model_api:
        cmd.append("--enable-model-api")

    if args.foreground:
        cmd.append("--foreground")

    logger.info("Starting TorchServe: %s", " ".join(cmd))
    process = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    return process


def wait_for_ready(timeout: int = 120) -> bool:
    """Wait for TorchServe to be ready."""
    import requests

    start = time.time()
    while time.time() - start < timeout:
        try:
            resp = requests.get("http://localhost:8080/ping", timeout=2)
            if resp.status_code == 200:
                return True
        except Exception:
            pass
        time.sleep(2)
    return False


def stop_torchserve() -> None:
    """Stop TorchServe gracefully."""
    logger.info("Stopping TorchServe...")
    subprocess.run(
        [sys.executable, "-m", "torchserve", "--stop"],
        capture_output=True,
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--model-store",
        type=str,
        default="model_store",
        help="Path to the model store directory (default: model_store)",
    )
    parser.add_argument(
        "--models",
        type=str,
        help="Models to load at startup (e.g., 'resnet50=resnet50.mar')",
    )
    parser.add_argument(
        "--config",
        type=str,
        help="Path to config.properties file",
    )
    parser.add_argument(
        "--disable-token-auth",
        action="store_true",
        default=True,
        help="Disable token authentication (default: True for development)",
    )
    parser.add_argument(
        "--enable-model-api",
        action="store_true",
        default=True,
        help="Enable the Management API (default: True)",
    )
    parser.add_argument(
        "--foreground",
        action="store_true",
        help="Run in foreground (block until server exits)",
    )
    parser.add_argument(
        "--timeout",
        type=int,
        default=120,
        help="Startup timeout in seconds (default: 120)",
    )

    args = parser.parse_args()

    # Handle graceful shutdown
    def signal_handler(sig: int, frame: object) -> None:
        stop_torchserve()
        sys.exit(0)

    signal.signal(signal.SIGINT, signal_handler)
    signal.signal(signal.SIGTERM, signal_handler)

    # Stop any existing instance
    stop_torchserve()
    time.sleep(2)

    # Start server
    process = start_torchserve(args)

    # Wait for readiness
    logger.info("Waiting for TorchServe to be ready...")
    if wait_for_ready(timeout=args.timeout):
        logger.info("TorchServe is ready!")
        logger.info("  Inference API: http://localhost:8080")
        logger.info("  Management API: http://localhost:8081")
        logger.info("  Metrics API: http://localhost:8082")
        logger.info("Press Ctrl+C to stop the server")
    else:
        logger.error("TorchServe did not start within %d seconds", args.timeout)
        process.terminate()
        sys.exit(1)

    # Keep running until interrupted
    try:
        process.wait()
    except KeyboardInterrupt:
        stop_torchserve()


if __name__ == "__main__":
    main()
