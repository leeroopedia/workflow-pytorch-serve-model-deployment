"""Tests for archive configuration."""

from torchserve_deploy.archiver.config import ArchiveConfig


def test_archive_config_defaults():
    """ArchiveConfig should have sensible defaults."""
    config = ArchiveConfig(
        model_name="test_model",
        handler="image_classifier",
        version="1.0",
    )
    assert config.model_name == "test_model"
    assert config.handler == "image_classifier"
    assert config.version == "1.0"
    assert config.archive_format == "default"
    assert config.force is False
    assert config.extra_files == []


def test_archive_config_to_cli_args():
    """to_cli_args should produce valid command-line arguments."""
    config = ArchiveConfig(
        model_name="resnet50",
        handler="image_classifier",
        version="1.0",
        serialized_file="model.pt",
        extra_files=["index_to_name.json", "config.json"],
        export_path="model_store",
        force=True,
    )
    args = config.to_cli_args()

    assert "--model-name" in args
    assert "resnet50" in args
    assert "--serialized-file" in args
    assert "model.pt" in args
    assert "--extra-files" in args
    assert "index_to_name.json,config.json" in args
    assert "--force" in args


def test_archive_config_minimal_cli_args():
    """Minimal config should only include required args."""
    config = ArchiveConfig(
        model_name="test",
        handler="handler.py",
        version="1.0",
    )
    args = config.to_cli_args()

    assert "--serialized-file" not in args
    assert "--extra-files" not in args
    assert "--force" not in args
    assert "-r" not in args
