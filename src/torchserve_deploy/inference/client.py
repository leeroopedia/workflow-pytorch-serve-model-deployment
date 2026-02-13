"""
Inference client for TorchServe prediction API.

Provides a Python client for sending inference requests to TorchServe's
REST API endpoint (port 8080). Supports image, text, and JSON payloads.
This implements Step 6 of the deployment pipeline.
"""

import json
import logging
from pathlib import Path
from typing import Any, Dict, Optional, Union

import requests

logger = logging.getLogger(__name__)

DEFAULT_INFERENCE_URL = "http://localhost:8080"


class InferenceClient:
    """
    Client for TorchServe's Inference REST API.

    Sends prediction requests to a deployed model and returns results.
    Supports multiple input formats: raw bytes, files, JSON, and text.

    Args:
        inference_url: Base URL for the Inference API.
        timeout: Request timeout in seconds.

    Example:
        >>> client = InferenceClient()
        >>> result = client.predict_from_file("resnet50", "cat.jpg")
        >>> print(result)
        [{'class_name': 'tabby_cat', 'confidence': 0.9234}]
    """

    def __init__(
        self,
        inference_url: str = DEFAULT_INFERENCE_URL,
        timeout: int = 30,
    ) -> None:
        self.inference_url = inference_url.rstrip("/")
        self.timeout = timeout

    def predict(
        self,
        model_name: str,
        data: Union[bytes, str, Dict[str, Any]],
        content_type: Optional[str] = None,
    ) -> Any:
        """
        Send a prediction request to a deployed model.

        Args:
            model_name: Name of the registered model.
            data: Input data - bytes, text string, or JSON-serializable dict.
            content_type: MIME type of the input data. Auto-detected if not provided.

        Returns:
            Parsed response from the model (typically a dict or list).

        Raises:
            requests.HTTPError: If the prediction request fails.
        """
        url = f"{self.inference_url}/predictions/{model_name}"

        if isinstance(data, dict):
            content_type = content_type or "application/json"
            body = json.dumps(data).encode("utf-8")
        elif isinstance(data, str):
            content_type = content_type or "text/plain"
            body = data.encode("utf-8")
        else:
            content_type = content_type or "application/octet-stream"
            body = data

        headers = {"Content-Type": content_type}
        logger.info("Sending prediction request to %s", url)

        resp = requests.post(url, data=body, headers=headers, timeout=self.timeout)
        resp.raise_for_status()

        try:
            return resp.json()
        except json.JSONDecodeError:
            return resp.text

    def predict_from_file(
        self,
        model_name: str,
        file_path: str,
        content_type: Optional[str] = None,
    ) -> Any:
        """
        Send a file as input for prediction.

        Args:
            model_name: Name of the registered model.
            file_path: Path to the input file (image, text, etc.).
            content_type: MIME type. Auto-detected from extension if not provided.

        Returns:
            Parsed response from the model.
        """
        path = Path(file_path)
        if not path.is_file():
            raise FileNotFoundError(f"Input file not found: {file_path}")

        # Auto-detect content type from extension
        if content_type is None:
            ext_to_mime = {
                ".jpg": "image/jpeg",
                ".jpeg": "image/jpeg",
                ".png": "image/png",
                ".gif": "image/gif",
                ".txt": "text/plain",
                ".json": "application/json",
            }
            content_type = ext_to_mime.get(
                path.suffix.lower(), "application/octet-stream"
            )

        data = path.read_bytes()
        return self.predict(model_name, data, content_type=content_type)

    def ping(self) -> bool:
        """
        Check if TorchServe is running and responsive.

        Returns:
            True if the server is healthy, False otherwise.
        """
        try:
            resp = requests.get(f"{self.inference_url}/ping", timeout=5)
            return resp.status_code == 200
        except requests.ConnectionError:
            return False
