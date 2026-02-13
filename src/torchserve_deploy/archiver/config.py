"""
Configuration for model archive creation.

Defines the ArchiveConfig dataclass that mirrors the parameters accepted by
torch-model-archiver. This provides a programmatic alternative to CLI invocation.
"""

import os
from dataclasses import dataclass, field
from typing import List, Literal, Optional


@dataclass
class ArchiveConfig:
    """
    Configuration for creating a TorchServe Model Archive (.mar) file.

    Attributes:
        model_name: Name for the model archive (used as filename).
        handler: Path to the handler file or a built-in handler name
                 (e.g., 'image_classifier', 'text_classifier').
        version: Semantic version string for the model (e.g., '1.0').
        serialized_file: Path to the serialized model weights (.pt, .pth).
        model_file: Path to the Python file defining the model architecture
                    (required for eager-mode models, not for TorchScript).
        extra_files: List of additional files to include in the archive
                     (e.g., label mappings, tokenizer configs).
        export_path: Directory where the .mar file will be written.
        archive_format: Archive format - 'default' (zip), 'tgz', or 'no-archive'.
        requirements_file: Path to a requirements.txt for handler dependencies.
        config_file: Path to a model-config.yaml for runtime configuration.
        force: If True, overwrite an existing archive with the same name.

    Example:
        >>> config = ArchiveConfig(
        ...     model_name="resnet50",
        ...     handler="image_classifier",
        ...     version="1.0",
        ...     serialized_file="model.pt",
        ...     extra_files=["index_to_name.json"],
        ...     export_path="model_store",
        ... )
    """

    model_name: str
    handler: str
    version: str
    serialized_file: Optional[str] = None
    model_file: Optional[str] = None
    extra_files: List[str] = field(default_factory=list)
    export_path: str = field(default_factory=os.getcwd)
    archive_format: Literal["default", "tgz", "no-archive"] = "default"
    requirements_file: Optional[str] = None
    config_file: Optional[str] = None
    force: bool = False

    def to_cli_args(self) -> List[str]:
        """
        Convert this config to torch-model-archiver CLI arguments.

        Returns:
            List of command-line argument strings.
        """
        args = [
            "--model-name", self.model_name,
            "--version", self.version,
            "--handler", self.handler,
            "--export-path", self.export_path,
            "--archive-format", self.archive_format,
        ]

        if self.serialized_file:
            args.extend(["--serialized-file", self.serialized_file])

        if self.model_file:
            args.extend(["--model-file", self.model_file])

        if self.extra_files:
            args.extend(["--extra-files", ",".join(self.extra_files)])

        if self.requirements_file:
            args.extend(["-r", self.requirements_file])

        if self.config_file:
            args.extend(["--config-file", self.config_file])

        if self.force:
            args.append("--force")

        return args
