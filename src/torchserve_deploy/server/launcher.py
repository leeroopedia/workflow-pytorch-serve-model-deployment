"""
TorchServe server lifecycle management.

Provides functions to start and stop TorchServe, handling the underlying
subprocess and readiness checks. This is Step 4 of the deployment pipeline.
"""

import logging
import subprocess
import sys
import time
from typing import List, Optional

logger = logging.getLogger(__name__)

# Default TorchServe ports
DEFAULT_INFERENCE_PORT = 8080
DEFAULT_MANAGEMENT_PORT = 8081
DEFAULT_METRICS_PORT = 8082

# How long to wait for server startup
DEFAULT_STARTUP_TIMEOUT = 120


def start_server(
    model_store: str,
    models: Optional[str] = None,
    config_file: Optional[str] = None,
    disable_token_auth: bool = True,
    enable_model_api: bool = True,
    foreground: bool = False,
    extra_args: Optional[List[str]] = None,
) -> subprocess.Popen:
    """
    Start the TorchServe server.

    Launches TorchServe as a subprocess pointing to the given model store
    directory. Optionally registers models at startup via the --models flag.

    Args:
        model_store: Path to the directory containing .mar files.
        models: Models to load at startup (e.g., 'resnet50=resnet50.mar').
                Multiple models separated by commas.
        config_file: Path to a TorchServe config.properties file.
        disable_token_auth: Disable token-based auth (useful for development).
        enable_model_api: Enable the model management API endpoints.
        foreground: Run in foreground (blocks until server exits).
        extra_args: Additional CLI arguments to pass to torchserve.

    Returns:
        The subprocess.Popen instance for the running server.

    Raises:
        FileNotFoundError: If torchserve is not installed.
        subprocess.CalledProcessError: If server fails to start.
    """
    # Stop any existing instance first
    stop_server(quiet=True)

    cmd = [sys.executable, "-m", "torchserve", "--start", "--model-store", model_store]

    if models:
        cmd.extend(["--models", models])

    if config_file:
        cmd.extend(["--ts-config", config_file])

    if disable_token_auth:
        cmd.append("--disable-token-auth")

    if enable_model_api:
        cmd.append("--enable-model-api")

    if foreground:
        cmd.append("--foreground")

    if extra_args:
        cmd.extend(extra_args)

    logger.info("Starting TorchServe: %s", " ".join(cmd))

    process = subprocess.Popen(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )

    if not foreground:
        _wait_for_server_ready(process)

    return process


def stop_server(quiet: bool = False) -> None:
    """
    Stop a running TorchServe instance.

    Args:
        quiet: If True, suppress errors when no server is running.
    """
    cmd = [sys.executable, "-m", "torchserve", "--stop"]
    try:
        subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            check=True,
        )
        logger.info("TorchServe stopped")
    except (subprocess.CalledProcessError, FileNotFoundError) as e:
        if not quiet:
            logger.warning("Could not stop TorchServe: %s", e)


def _wait_for_server_ready(
    process: subprocess.Popen,
    timeout: int = DEFAULT_STARTUP_TIMEOUT,
) -> None:
    """
    Wait until TorchServe is ready to accept requests.

    Reads stdout from the server process looking for the startup complete
    message. Falls back to a timeout if the message is not detected.

    Args:
        process: The TorchServe subprocess.
        timeout: Maximum seconds to wait for startup.

    Raises:
        TimeoutError: If the server doesn't start within the timeout.
    """
    import select

    start_time = time.time()
    logger.info("Waiting for TorchServe to start (timeout=%ds)...", timeout)

    while time.time() - start_time < timeout:
        if process.poll() is not None:
            output = process.stdout.read() if process.stdout else ""
            raise RuntimeError(
                f"TorchServe exited with code {process.returncode}. Output:\n{output}"
            )

        # Check if server is responsive
        try:
            import requests

            resp = requests.get(
                f"http://localhost:{DEFAULT_INFERENCE_PORT}/ping",
                timeout=2,
            )
            if resp.status_code == 200:
                logger.info("TorchServe is ready")
                return
        except Exception:
            pass

        time.sleep(2)

    raise TimeoutError(
        f"TorchServe did not start within {timeout} seconds"
    )
