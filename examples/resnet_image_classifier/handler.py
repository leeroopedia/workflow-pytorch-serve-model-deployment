"""
Custom handler for ResNet image classification with TorchServe.

This example demonstrates how to write a custom handler that extends
BaseHandler with ImageNet-style preprocessing and label mapping.

Bundle this handler into a .mar archive:

    torch-model-archiver \\
        --model-name resnet50 \\
        --version 1.0 \\
        --serialized-file model.pt \\
        --handler examples/resnet_image_classifier/handler.py \\
        --extra-files examples/resnet_image_classifier/index_to_name.json \\
        --config-file config/model-config.yaml \\
        --export-path model_store
"""

import io
import json
import logging
import os
from typing import Any, Dict, List

import torch
from PIL import Image
from torchvision import transforms
from ts.torch_handler.base_handler import BaseHandler

logger = logging.getLogger(__name__)


class ResNetHandler(BaseHandler):
    """
    Custom handler for ResNet image classification.

    Preprocesses images with standard ImageNet normalization, runs inference
    through a TorchScript ResNet model, and returns top-5 predictions with
    class names and confidence scores.
    """

    def __init__(self) -> None:
        super().__init__()
        self.transform = transforms.Compose([
            transforms.Resize(256),
            transforms.CenterCrop(224),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225],
            ),
        ])
        self.label_mapping: Dict[str, str] = {}
        self.top_k: int = 5

    def initialize(self, context: Any) -> None:
        """Load the model and label mapping."""
        super().initialize(context)

        # Load label mapping if available in the archive
        model_dir = context.system_properties["model_dir"]
        mapping_path = os.path.join(model_dir, "index_to_name.json")
        if os.path.isfile(mapping_path):
            with open(mapping_path, "r") as f:
                self.label_mapping = json.load(f)
            logger.info(
                "Loaded %d class labels from index_to_name.json",
                len(self.label_mapping),
            )

        # Read top_k from config if available
        yaml_config = getattr(context, "model_yaml_config", {}) or {}
        handler_config = yaml_config.get("handler", {})
        self.top_k = handler_config.get("top_k", 5)

    def preprocess(self, data: List[Dict[str, Any]]) -> torch.Tensor:
        """Decode images from request payloads and apply transforms."""
        images = []
        for row in data:
            image_data = row.get("data") or row.get("body")
            if isinstance(image_data, (bytes, bytearray)):
                image = Image.open(io.BytesIO(image_data)).convert("RGB")
            else:
                raise ValueError("Expected image bytes in request body")
            images.append(self.transform(image))

        return torch.stack(images).to(self.device)

    def inference(self, data: torch.Tensor, *args: Any, **kwargs: Any) -> torch.Tensor:
        """Run the forward pass with inference mode enabled."""
        with torch.inference_mode():
            return self.model(data)

    def postprocess(self, data: torch.Tensor) -> List[Dict[str, Any]]:
        """Return top-k predictions with class names and confidences."""
        probs = torch.nn.functional.softmax(data, dim=1)
        top_probs, top_indices = torch.topk(probs, self.top_k, dim=1)

        results = []
        for batch_idx in range(top_probs.shape[0]):
            predictions = []
            for k in range(self.top_k):
                class_idx = top_indices[batch_idx][k].item()
                confidence = top_probs[batch_idx][k].item()
                class_name = self.label_mapping.get(str(class_idx), str(class_idx))
                predictions.append({
                    "class_index": class_idx,
                    "class_name": class_name,
                    "confidence": round(confidence, 4),
                })
            results.append(predictions)

        return results
