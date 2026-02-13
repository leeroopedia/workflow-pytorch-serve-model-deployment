"""TorchServe server management: start, stop, and model registration."""

from torchserve_deploy.server.launcher import start_server, stop_server
from torchserve_deploy.server.management import (
    register_model,
    scale_workers,
    unregister_model,
)

__all__ = [
    "start_server",
    "stop_server",
    "register_model",
    "scale_workers",
    "unregister_model",
]
