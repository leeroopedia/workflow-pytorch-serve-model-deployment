"""
TorchServe Management API client.

Provides Python functions for the TorchServe Management REST API (port 8081).
Handles model registration, scaling, and lifecycle management. This covers
Steps 5 and 6 of the deployment pipeline.

See Also:
    https://pytorch.org/serve/management_api.html
"""

import logging
from typing import Any, Dict, Optional

import requests

logger = logging.getLogger(__name__)

DEFAULT_MANAGEMENT_URL = "http://localhost:8081"


def register_model(
    model_name: str,
    url: str,
    initial_workers: int = 1,
    batch_size: Optional[int] = None,
    max_batch_delay: Optional[int] = None,
    response_timeout: Optional[int] = None,
    synchronous: bool = True,
    management_url: str = DEFAULT_MANAGEMENT_URL,
) -> Dict[str, Any]:
    """
    Register a model with TorchServe via the Management API.

    Args:
        model_name: Name to register the model under.
        url: Path or URL to the .mar file (relative to model_store or absolute).
        initial_workers: Number of workers to launch immediately.
        batch_size: Maximum batch size for inference.
        max_batch_delay: Maximum delay (ms) to wait for a full batch.
        response_timeout: Inference response timeout (seconds).
        synchronous: Wait for workers to finish loading before returning.
        management_url: Base URL for the Management API.

    Returns:
        Response JSON from the Management API.

    Raises:
        requests.HTTPError: If registration fails.
    """
    params: Dict[str, Any] = {
        "model_name": model_name,
        "url": url,
        "initial_workers": initial_workers,
        "synchronous": str(synchronous).lower(),
    }

    if batch_size is not None:
        params["batch_size"] = batch_size
    if max_batch_delay is not None:
        params["max_batch_delay"] = max_batch_delay
    if response_timeout is not None:
        params["response_timeout"] = response_timeout

    logger.info("Registering model '%s' from %s", model_name, url)
    resp = requests.post(f"{management_url}/models", params=params, timeout=120)
    resp.raise_for_status()

    logger.info("Model '%s' registered with %d worker(s)", model_name, initial_workers)
    return resp.json() if resp.text else {"status": "registered"}


def scale_workers(
    model_name: str,
    min_worker: int = 1,
    max_worker: Optional[int] = None,
    synchronous: bool = True,
    management_url: str = DEFAULT_MANAGEMENT_URL,
) -> Dict[str, Any]:
    """
    Scale the number of workers for a registered model.

    Args:
        model_name: Name of the registered model.
        min_worker: Minimum number of workers.
        max_worker: Maximum number of workers (defaults to min_worker).
        synchronous: Wait for scaling to complete.
        management_url: Base URL for the Management API.

    Returns:
        Response JSON from the Management API.

    Raises:
        requests.HTTPError: If scaling fails.
    """
    if max_worker is None:
        max_worker = min_worker

    params: Dict[str, Any] = {
        "min_worker": min_worker,
        "max_worker": max_worker,
        "synchronous": str(synchronous).lower(),
    }

    logger.info(
        "Scaling model '%s' to %d-%d workers", model_name, min_worker, max_worker
    )
    resp = requests.put(
        f"{management_url}/models/{model_name}",
        params=params,
        timeout=120,
    )
    resp.raise_for_status()

    logger.info("Model '%s' scaled successfully", model_name)
    return resp.json() if resp.text else {"status": "scaled"}


def unregister_model(
    model_name: str,
    management_url: str = DEFAULT_MANAGEMENT_URL,
) -> Dict[str, Any]:
    """
    Unregister a model from TorchServe.

    Args:
        model_name: Name of the registered model.
        management_url: Base URL for the Management API.

    Returns:
        Response JSON from the Management API.
    """
    logger.info("Unregistering model '%s'", model_name)
    resp = requests.delete(
        f"{management_url}/models/{model_name}",
        timeout=30,
    )
    resp.raise_for_status()

    logger.info("Model '%s' unregistered", model_name)
    return resp.json() if resp.text else {"status": "unregistered"}


def list_models(
    management_url: str = DEFAULT_MANAGEMENT_URL,
) -> Dict[str, Any]:
    """
    List all registered models.

    Args:
        management_url: Base URL for the Management API.

    Returns:
        Dict with 'models' key containing list of model info dicts.
    """
    resp = requests.get(f"{management_url}/models", timeout=10)
    resp.raise_for_status()
    return resp.json()


def describe_model(
    model_name: str,
    management_url: str = DEFAULT_MANAGEMENT_URL,
) -> Dict[str, Any]:
    """
    Get detailed information about a registered model.

    Args:
        model_name: Name of the registered model.
        management_url: Base URL for the Management API.

    Returns:
        Model description including workers, batch configuration, and status.
    """
    resp = requests.get(f"{management_url}/models/{model_name}", timeout=10)
    resp.raise_for_status()
    return resp.json()
