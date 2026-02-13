"""
YAML configuration utilities.

Handles reading and writing model-config.yaml files used by TorchServe
for runtime configuration (worker scaling, batch size, device settings,
handler parameters, and torch.compile options).
"""

import logging
from pathlib import Path
from typing import Any, Dict

import yaml

logger = logging.getLogger(__name__)


def load_yaml_config(yaml_file_path: str) -> Dict[str, Any]:
    """
    Load a YAML configuration file.

    Args:
        yaml_file_path: Path to the YAML file.

    Returns:
        Parsed configuration as a dictionary.

    Raises:
        FileNotFoundError: If the YAML file doesn't exist.
    """
    path = Path(yaml_file_path)
    if not path.is_file():
        raise FileNotFoundError(f"Config file not found: {yaml_file_path}")

    with open(path, "r") as f:
        config = yaml.safe_load(f)

    return config or {}


def write_yaml_config(config: Dict[str, Any], yaml_file_path: str) -> None:
    """
    Write a configuration dictionary to a YAML file.

    Args:
        config: Configuration dictionary to write.
        yaml_file_path: Path where the YAML file will be created.
    """
    path = Path(yaml_file_path)
    path.parent.mkdir(parents=True, exist_ok=True)

    with open(path, "w") as f:
        yaml.dump(config, f, default_flow_style=False, sort_keys=False)

    logger.info("Config written to %s", yaml_file_path)


def create_default_config(
    min_workers: int = 1,
    max_workers: int = 1,
    batch_size: int = 1,
    max_batch_delay: int = 200,
    response_timeout: int = 120,
    device_type: str = "cpu",
) -> Dict[str, Any]:
    """
    Create a default model-config.yaml configuration dictionary.

    Args:
        min_workers: Minimum number of backend workers.
        max_workers: Maximum number of backend workers.
        batch_size: Maximum batch size for inference.
        max_batch_delay: Maximum delay (ms) to wait for a full batch.
        response_timeout: Timeout (seconds) for a single inference request.
        device_type: Device type ('cpu' or 'gpu').

    Returns:
        Configuration dictionary ready for YAML serialization.

    Example:
        >>> config = create_default_config(batch_size=4, device_type="gpu")
        >>> write_yaml_config(config, "config/model-config.yaml")
    """
    return {
        "minWorkers": min_workers,
        "maxWorkers": max_workers,
        "batchSize": batch_size,
        "maxBatchDelay": max_batch_delay,
        "responseTimeout": response_timeout,
        "deviceType": device_type,
    }
