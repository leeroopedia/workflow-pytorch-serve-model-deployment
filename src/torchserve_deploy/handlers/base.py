"""
Base handler template for TorchServe custom handlers.

TorchServe handlers define the preprocess-inference-postprocess pipeline that
executes for each prediction request. This module provides a CustomHandler base
class that extends TorchServe's BaseHandler with structured logging, YAML config
support, and a clean override pattern.

Usage:
    Subclass CustomHandler and override preprocess(), inference(), and/or
    postprocess() to implement your model-specific logic. The handler is loaded
    by TorchServe when a model is registered.

See Also:
    - TorchServe BaseHandler: https://pytorch.org/serve/custom_service.html
    - ts.torch_handler.base_handler.BaseHandler
"""

import logging
import time
from abc import abstractmethod
from typing import Any, Dict, List, Optional

import torch

logger = logging.getLogger(__name__)


class CustomHandler:
    """
    Base class for custom TorchServe inference handlers.

    Implements the standard preprocess -> inference -> postprocess pipeline.
    Subclasses should override the relevant methods to customize behavior
    for their specific model architecture and input/output formats.

    Attributes:
        model: The loaded PyTorch model.
        device: The torch device (cpu/cuda) assigned to this worker.
        initialized: Whether initialize() has been called successfully.
        context: The TorchServe Context object with model metadata.
    """

    def __init__(self) -> None:
        self.model: Optional[torch.nn.Module] = None
        self.device: Optional[torch.device] = None
        self.initialized: bool = False
        self.context: Optional[Any] = None
        self.model_dir: Optional[str] = None
        self.manifest: Optional[Dict[str, Any]] = None

    def initialize(self, context: Any) -> None:
        """
        Load the model and prepare for inference.

        Called once when TorchServe loads the model. Reads the serialized model
        file from the model archive, loads it onto the assigned device, and sets
        the model to eval mode.

        Args:
            context: TorchServe Context object containing model_dir, gpu_id,
                     manifest, and model_yaml_config.
        """
        self.context = context
        properties = context.system_properties
        self.model_dir = properties.get("model_dir")
        gpu_id = properties.get("gpu_id")

        # Determine device
        if torch.cuda.is_available() and gpu_id is not None:
            self.device = torch.device(f"cuda:{gpu_id}")
            logger.info("Using GPU device: %s", self.device)
        else:
            self.device = torch.device("cpu")
            logger.info("Using CPU device")

        # Load the model - subclasses can override this behavior
        self.model = self._load_model()
        if self.model is not None:
            self.model.to(self.device)
            self.model.eval()

        self.initialized = True
        logger.info("Handler initialized successfully")

    @abstractmethod
    def _load_model(self) -> torch.nn.Module:
        """
        Load the model from the model directory.

        Subclasses must implement this to load their specific model format
        (TorchScript, eager state_dict, etc.).

        Returns:
            The loaded PyTorch model.
        """
        raise NotImplementedError

    def preprocess(self, data: List[Dict[str, Any]]) -> Any:
        """
        Transform raw request input into model-ready tensors.

        Override this method to implement input parsing, tokenization,
        image decoding, normalization, or other preprocessing steps.

        Args:
            data: List of request input dicts. Each dict contains the raw
                  request body under the 'body' key.

        Returns:
            Preprocessed data ready for model inference. Typically a tensor
            or tuple of tensors moved to self.device.
        """
        preprocessed = []
        for request in data:
            body = request.get("body") or request.get("data")
            if isinstance(body, (bytes, bytearray)):
                body = body.decode("utf-8")
            preprocessed.append(body)
        return preprocessed

    @torch.inference_mode()
    def inference(self, data: Any, *args: Any, **kwargs: Any) -> Any:
        """
        Run model forward pass on preprocessed data.

        Args:
            data: Preprocessed input from preprocess().

        Returns:
            Raw model output (logits, embeddings, etc.).
        """
        if self.model is None:
            raise RuntimeError("Model not loaded. Call initialize() first.")
        return self.model(data)

    def postprocess(self, data: Any) -> List[Any]:
        """
        Transform raw model output into the API response format.

        Override this to apply argmax, label mapping, confidence thresholds,
        or other post-processing logic.

        Args:
            data: Raw output from inference().

        Returns:
            List of response objects, one per request in the batch.
        """
        if isinstance(data, torch.Tensor):
            return data.tolist()
        return [data]

    def handle(self, data: List[Dict[str, Any]], context: Any) -> List[Any]:
        """
        Entry point for TorchServe. Orchestrates the full prediction pipeline.

        This method is called by TorchServe for each batch of requests.
        It runs preprocess -> inference -> postprocess and returns results.

        Args:
            data: Batch of request input dicts.
            context: TorchServe Context object.

        Returns:
            List of prediction results, one per request.
        """
        if not self.initialized:
            self.initialize(context)

        start_time = time.time()

        preprocessed = self.preprocess(data)
        logger.debug("Preprocess completed in %.3fs", time.time() - start_time)

        infer_start = time.time()
        output = self.inference(preprocessed)
        logger.debug("Inference completed in %.3fs", time.time() - infer_start)

        post_start = time.time()
        result = self.postprocess(output)
        logger.debug("Postprocess completed in %.3fs", time.time() - post_start)

        logger.info(
            "Batch of %d processed in %.3fs", len(data), time.time() - start_time
        )
        return result
