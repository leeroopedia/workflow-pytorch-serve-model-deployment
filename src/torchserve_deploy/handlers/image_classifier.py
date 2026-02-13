"""
Image classification handler for TorchServe.

Loads a TorchScript or eager-mode image classification model and processes
image inputs through standard ImageNet-style preprocessing. Supports label
mapping via an index_to_name.json file bundled in the model archive.

Usage:
    Use this handler when packaging an image classifier with torch-model-archiver:

        torch-model-archiver \\
            --model-name resnet50 \\
            --version 1.0 \\
            --serialized-file model.pt \\
            --handler torchserve_deploy.handlers.image_classifier \\
            --extra-files index_to_name.json
"""

import io
import json
import logging
import os
from typing import Any, Dict, List, Optional

import torch
from PIL import Image
from torchvision import transforms

from torchserve_deploy.handlers.base import CustomHandler

logger = logging.getLogger(__name__)

# Standard ImageNet normalization
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]
DEFAULT_IMAGE_SIZE = 224


class ImageClassifierHandler(CustomHandler):
    """
    Handler for image classification models.

    Expects image inputs (JPEG/PNG bytes) and returns predicted class labels
    with confidence scores. Supports both TorchScript and eager-mode models.

    The handler looks for an optional 'index_to_name.json' in the model archive
    to map class indices to human-readable labels.
    """

    def __init__(self) -> None:
        super().__init__()
        self.label_mapping: Optional[Dict[str, str]] = None
        self.image_size: int = DEFAULT_IMAGE_SIZE
        self.transform: Optional[transforms.Compose] = None

    def initialize(self, context: Any) -> None:
        """Load model and prepare image transforms."""
        super().initialize(context)

        # Load label mapping if available
        mapping_path = os.path.join(self.model_dir, "index_to_name.json")
        if os.path.isfile(mapping_path):
            with open(mapping_path, "r") as f:
                self.label_mapping = json.load(f)
            logger.info("Loaded label mapping with %d classes", len(self.label_mapping))

        # Read image size from config if provided
        yaml_config = getattr(context, "model_yaml_config", None) or {}
        handler_config = yaml_config.get("handler", {})
        self.image_size = handler_config.get("image_size", DEFAULT_IMAGE_SIZE)

        # Build preprocessing pipeline
        self.transform = transforms.Compose([
            transforms.Resize(self.image_size + 32),
            transforms.CenterCrop(self.image_size),
            transforms.ToTensor(),
            transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ])

        logger.info("Image classifier handler ready (image_size=%d)", self.image_size)

    def _load_model(self) -> torch.nn.Module:
        """Load a TorchScript or serialized model from the archive."""
        manifest = self.context.manifest
        model_file = manifest.get("model", {}).get("serializedFile")

        if model_file is None:
            # Fall back to finding a .pt file in model_dir
            for fname in os.listdir(self.model_dir):
                if fname.endswith(".pt") or fname.endswith(".pth"):
                    model_file = fname
                    break

        if model_file is None:
            raise FileNotFoundError(
                f"No serialized model file found in {self.model_dir}"
            )

        model_path = os.path.join(self.model_dir, model_file)
        logger.info("Loading model from %s", model_path)

        model = torch.jit.load(model_path, map_location=self.device)
        return model

    def preprocess(self, data: List[Dict[str, Any]]) -> torch.Tensor:
        """
        Decode and normalize a batch of images.

        Args:
            data: List of request dicts. Each must contain image bytes
                  under the 'body' or 'data' key.

        Returns:
            Batch tensor of shape (N, 3, H, W) on self.device.
        """
        images = []
        for request in data:
            image_bytes = request.get("body") or request.get("data")
            if isinstance(image_bytes, (str,)):
                raise ValueError(
                    "Expected image bytes, got string. Send binary image data."
                )
            image = Image.open(io.BytesIO(image_bytes)).convert("RGB")
            tensor = self.transform(image)
            images.append(tensor)

        batch = torch.stack(images).to(self.device)
        return batch

    def postprocess(self, data: torch.Tensor) -> List[Dict[str, Any]]:
        """
        Convert model logits to class predictions with confidence scores.

        Args:
            data: Model output tensor of shape (N, num_classes).

        Returns:
            List of dicts with 'class_index', 'class_name', and 'confidence'.
        """
        probabilities = torch.nn.functional.softmax(data, dim=1)
        confidences, class_indices = torch.max(probabilities, dim=1)

        results = []
        for idx in range(class_indices.shape[0]):
            class_idx = class_indices[idx].item()
            confidence = confidences[idx].item()

            class_name = str(class_idx)
            if self.label_mapping:
                class_name = self.label_mapping.get(str(class_idx), class_name)

            results.append({
                "class_index": class_idx,
                "class_name": class_name,
                "confidence": round(confidence, 4),
            })

        return results
