"""Custom inference handlers for TorchServe."""

from torchserve_deploy.handlers.base import CustomHandler
from torchserve_deploy.handlers.image_classifier import ImageClassifierHandler

__all__ = ["CustomHandler", "ImageClassifierHandler"]
