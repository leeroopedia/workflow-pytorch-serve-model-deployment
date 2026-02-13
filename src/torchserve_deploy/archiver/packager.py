"""
Model archive packager.

Wraps the torch-model-archiver tool to create .mar files either via CLI
subprocess or via the Python API (if available). This module is Step 3
of the TorchServe deployment pipeline.
"""

import logging
import os
import subprocess
import sys
from typing import Optional

from torchserve_deploy.archiver.config import ArchiveConfig

logger = logging.getLogger(__name__)


def create_model_archive(config: ArchiveConfig) -> str:
    """
    Create a TorchServe Model Archive (.mar) file.

    Invokes torch-model-archiver with the provided configuration to package
    the model handler, weights, and extra files into a distributable archive.

    Args:
        config: ArchiveConfig specifying all archive parameters.

    Returns:
        Path to the created .mar file.

    Raises:
        FileNotFoundError: If required input files don't exist.
        subprocess.CalledProcessError: If torch-model-archiver fails.
        RuntimeError: If the archive wasn't created.
    """
    _validate_config(config)

    # Ensure export directory exists
    os.makedirs(config.export_path, exist_ok=True)

    # Build and run torch-model-archiver command
    cmd = [sys.executable, "-m", "model_archiver", *config.to_cli_args()]
    logger.info("Creating model archive: %s", " ".join(cmd))

    try:
        result = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            check=True,
        )
        if result.stdout:
            logger.debug("Archiver stdout: %s", result.stdout.strip())
    except subprocess.CalledProcessError as e:
        logger.error("torch-model-archiver failed: %s", e.stderr)
        raise

    # Determine output path
    if config.archive_format == "tgz":
        ext = ".tar.gz"
    elif config.archive_format == "no-archive":
        ext = ""
    else:
        ext = ".mar"

    archive_path = os.path.join(config.export_path, config.model_name + ext)

    if config.archive_format != "no-archive" and not os.path.isfile(archive_path):
        raise RuntimeError(
            f"Archive was not created at expected path: {archive_path}"
        )

    logger.info("Model archive created: %s", archive_path)
    return archive_path


def create_model_archive_cli(
    model_name: str,
    handler: str,
    version: str = "1.0",
    serialized_file: Optional[str] = None,
    extra_files: Optional[str] = None,
    export_path: str = "model_store",
    config_file: Optional[str] = None,
    force: bool = False,
) -> str:
    """
    Convenience function to create a model archive with common defaults.

    This wraps create_model_archive() with a simplified interface for
    the most common use case: packaging a TorchScript model with optional
    extra files.

    Args:
        model_name: Name for the model archive.
        handler: Handler path or built-in name.
        version: Model version string.
        serialized_file: Path to model weights (.pt).
        extra_files: Comma-separated list of extra file paths.
        export_path: Output directory for the .mar file.
        config_file: Path to model-config.yaml.
        force: Overwrite existing archive.

    Returns:
        Path to the created .mar file.
    """
    extra_list = []
    if extra_files:
        extra_list = [f.strip() for f in extra_files.split(",")]

    config = ArchiveConfig(
        model_name=model_name,
        handler=handler,
        version=version,
        serialized_file=serialized_file,
        extra_files=extra_list,
        export_path=export_path,
        config_file=config_file,
        force=force,
    )

    return create_model_archive(config)


def _validate_config(config: ArchiveConfig) -> None:
    """Validate that required files exist before attempting to archive."""
    if config.serialized_file and not os.path.isfile(config.serialized_file):
        raise FileNotFoundError(
            f"Serialized model file not found: {config.serialized_file}"
        )

    if config.model_file and not os.path.isfile(config.model_file):
        raise FileNotFoundError(
            f"Model architecture file not found: {config.model_file}"
        )

    for extra in config.extra_files:
        if not os.path.isfile(extra):
            raise FileNotFoundError(f"Extra file not found: {extra}")

    if config.requirements_file and not os.path.isfile(config.requirements_file):
        raise FileNotFoundError(
            f"Requirements file not found: {config.requirements_file}"
        )

    if config.config_file and not os.path.isfile(config.config_file):
        raise FileNotFoundError(f"Config file not found: {config.config_file}")
