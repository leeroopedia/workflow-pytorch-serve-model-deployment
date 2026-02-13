"""Tests for configuration utilities."""

import os
import tempfile

import pytest
import yaml

from torchserve_deploy.utils.config import (
    create_default_config,
    load_yaml_config,
    write_yaml_config,
)


def test_create_default_config():
    """Default config should contain expected keys with specified values."""
    config = create_default_config(batch_size=4, device_type="gpu")
    assert config["batchSize"] == 4
    assert config["deviceType"] == "gpu"
    assert config["minWorkers"] == 1
    assert config["maxWorkers"] == 1
    assert config["maxBatchDelay"] == 200
    assert config["responseTimeout"] == 120


def test_write_and_load_yaml_config():
    """Round-trip: write config to YAML and read it back."""
    config = create_default_config(batch_size=8)

    with tempfile.NamedTemporaryFile(suffix=".yaml", delete=False, mode="w") as f:
        path = f.name

    try:
        write_yaml_config(config, path)
        loaded = load_yaml_config(path)
        assert loaded == config
    finally:
        os.unlink(path)


def test_load_yaml_config_file_not_found():
    """Should raise FileNotFoundError for missing file."""
    with pytest.raises(FileNotFoundError):
        load_yaml_config("/nonexistent/path/config.yaml")
