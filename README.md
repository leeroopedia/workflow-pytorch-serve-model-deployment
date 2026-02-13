# PyTorch Serve Model Deployment

> End-to-end pipeline for packaging and serving PyTorch models with TorchServe: from handler development to production inference.

## Overview

### What is this?

A complete workflow for deploying trained PyTorch models behind a REST API using [TorchServe](https://pytorch.org/serve/). It covers every step from writing a custom inference handler, packaging model artifacts into a distributable archive, starting the serving infrastructure, and running predictions.

### Why use this?

Deploying a trained model into a production-ready API involves multiple tools and configuration steps: serializing the model, writing preprocessing/postprocessing logic, packaging everything into a portable archive, configuring worker scaling and batching, and wiring up the serving infrastructure. This workflow codifies that entire process into reusable scripts and library code, so you can go from a `.pt` model file to a running inference endpoint with a few commands.

### When to use this?

Use this workflow when you have a trained PyTorch model (TorchScript or eager-mode state dict) and need to serve it via a REST or gRPC API. This is the standard "getting started" path for any TorchServe deployment.

**Example use cases:**

- Deploy an image classification model (ResNet, EfficientNet) for a web application
- Serve a custom PyTorch model behind a REST API for batch or real-time inference
- Package model artifacts into a portable `.mar` archive for distribution across environments
- Scale model workers and configure batching for production throughput

---

## Quick Start

### Prerequisites

- Python 3.10+
- Java 17+ (required by TorchServe's Java frontend)
- CUDA toolkit (optional, for GPU inference)

### Installation

```bash
git clone https://github.com/leeroopedia/workflow-pytorch-serve-model-deployment.git
cd workflow-pytorch-serve-model-deployment
pip install -r requirements.txt
```

### Basic Usage

The full deployment runs in four commands:

```bash
# 1. Export a pretrained ResNet-50 to TorchScript
python scripts/export_model.py --model resnet50 --output model.pt --trace

# 2. Package into a TorchServe model archive (.mar)
python scripts/archive_model.py \
    --model-name resnet50 \
    --serialized-file model.pt \
    --handler examples/resnet_image_classifier/handler.py \
    --extra-files examples/resnet_image_classifier/index_to_name.json \
    --config-file config/model-config.yaml \
    --export-path model_store

# 3. Start TorchServe with the model
python scripts/serve.py --model-store model_store --models resnet50=resnet50.mar

# 4. Run inference
curl -X POST http://localhost:8080/predictions/resnet50 -T cat.jpg
```

---

## Project Structure

```
workflow-pytorch-serve-model-deployment/
├── README.md
├── requirements.txt
├── .gitignore
├── config/
│   ├── model-config.yaml          # Default model runtime config (workers, batching, device)
│   └── config.properties          # TorchServe server-level config (ports, metrics)
├── src/
│   └── torchserve_deploy/
│       ├── __init__.py
│       ├── handlers/              # Custom inference handlers
│       │   ├── __init__.py
│       │   ├── base.py            # Base handler with preprocess/inference/postprocess pattern
│       │   └── image_classifier.py # Image classification handler with ImageNet preprocessing
│       ├── archiver/              # Model archive (.mar) creation
│       │   ├── __init__.py
│       │   ├── config.py          # ArchiveConfig dataclass
│       │   └── packager.py        # Programmatic archive creation wrapper
│       ├── server/                # TorchServe lifecycle management
│       │   ├── __init__.py
│       │   ├── launcher.py        # Start/stop TorchServe subprocess
│       │   └── management.py      # Management API client (register, scale, list models)
│       ├── inference/             # Inference client
│       │   ├── __init__.py
│       │   └── client.py          # Python client for the prediction API
│       └── utils/
│           ├── __init__.py
│           └── config.py          # YAML config read/write utilities
├── scripts/
│   ├── export_model.py            # Export torchvision models to TorchScript
│   ├── archive_model.py           # Create .mar archives via CLI
│   ├── serve.py                   # Start TorchServe and manage lifecycle
│   └── test_inference.py          # Send test prediction requests
├── examples/
│   └── resnet_image_classifier/   # Complete working example
│       ├── handler.py             # Custom ResNet handler with top-k predictions
│       ├── index_to_name.json     # ImageNet class label mapping (subset)
│       ├── model-config.yaml      # Example model configuration
│       └── README.md              # Step-by-step example instructions
└── tests/
    ├── __init__.py
    ├── test_config.py             # Config utility tests
    └── test_archive_config.py     # Archive config tests
```

**Why this structure?**

This is an inference/serving workflow, so the code is organized around the deployment pipeline stages: handlers (Step 1), archiver (Step 3), server (Steps 4-5), and inference client (Step 6). The `scripts/` directory provides clear CLI entry points for each stage, while `src/` contains the reusable library code. The `config/` directory separates runtime configuration from code, and `examples/` gives a full working deployment that can be run out of the box.

---

## Configuration

TorchServe uses two levels of configuration:

1. **`config/config.properties`** — Server-level settings (ports, metrics mode)
2. **`config/model-config.yaml`** — Per-model settings (workers, batching, handler params)

### Key Parameters

| Parameter | File | Description | Default |
|-----------|------|-------------|---------|
| `minWorkers` | model-config.yaml | Minimum backend workers per model | `1` |
| `maxWorkers` | model-config.yaml | Maximum backend workers per model | `1` |
| `batchSize` | model-config.yaml | Max requests grouped into one inference call | `1` |
| `maxBatchDelay` | model-config.yaml | Milliseconds to wait for a full batch | `200` |
| `responseTimeout` | model-config.yaml | Seconds before an inference request times out | `120` |
| `deviceType` | model-config.yaml | `cpu` or `gpu` | `cpu` |
| `handler.*` | model-config.yaml | Custom handler parameters (image_size, top_k, etc.) | varies |
| `inference_address` | config.properties | Inference API bind address | `http://0.0.0.0:8080` |
| `management_address` | config.properties | Management API bind address | `http://0.0.0.0:8081` |
| `metrics_address` | config.properties | Metrics API bind address | `http://0.0.0.0:8082` |

---

## Detailed Usage

### Step-by-Step Guide

#### Step 1: Develop the Inference Handler

Create a handler that defines how TorchServe loads your model and processes requests. Extend `BaseHandler` and override `preprocess`, `inference`, and `postprocess`:

```python
from ts.torch_handler.base_handler import BaseHandler

class MyHandler(BaseHandler):
    def preprocess(self, data):
        # Parse and transform raw input
        ...

    def inference(self, data):
        # Run model forward pass
        ...

    def postprocess(self, data):
        # Format output for the API response
        ...
```

TorchServe also provides built-in handlers: `image_classifier`, `text_classifier`, `object_detector`, `image_segmenter`.

#### Step 2: Prepare Model Artifacts

Gather your model files:
- **Serialized weights**: `.pt` (TorchScript) or `.pth` (state dict)
- **Model architecture file**: Required for eager-mode models (not needed for TorchScript)
- **Extra files**: Label mappings (`index_to_name.json`), tokenizer configs, etc.
- **model-config.yaml**: Runtime configuration for workers, batching, and device

#### Step 3: Create Model Archive

```bash
python scripts/archive_model.py \
    --model-name my_model \
    --serialized-file weights.pt \
    --handler my_handler.py \
    --extra-files index_to_name.json \
    --config-file config/model-config.yaml \
    --export-path model_store
```

This produces `model_store/my_model.mar` — a self-contained, redistributable archive.

#### Step 4: Start TorchServe

```bash
python scripts/serve.py --model-store model_store --models my_model=my_model.mar
```

TorchServe starts three API endpoints:
- **Inference**: `http://localhost:8080` — send prediction requests
- **Management**: `http://localhost:8081` — register/scale/remove models
- **Metrics**: `http://localhost:8082` — Prometheus-format metrics

#### Step 5: Register and Scale (optional)

If you didn't load models at startup, register them via the Management API:

```bash
# Register
curl -X POST "http://localhost:8081/models?model_name=my_model&url=my_model.mar&initial_workers=1&synchronous=true"

# Scale workers
curl -X PUT "http://localhost:8081/models/my_model?min_worker=4&max_worker=4"
```

#### Step 6: Run Inference

```bash
# Image input
curl -X POST http://localhost:8080/predictions/my_model -T input.jpg

# JSON input
curl -X POST http://localhost:8080/predictions/my_model \
    -H "Content-Type: application/json" \
    -d '{"text": "sample input"}'
```

### Advanced Options

| Flag / Variable | Description |
|-----------------|-------------|
| `--trace` | Use `torch.jit.trace` instead of `torch.jit.script` when exporting |
| `--archive-format tgz` | Use tar.gz format for large models (avoids zip size limits) |
| `--disable-token-auth` | Disable API token authentication (development only) |
| `--foreground` | Run TorchServe in foreground mode (blocks until exit) |
| `pt2.compile.enable: true` | Enable `torch.compile` acceleration in model-config.yaml |

---

## Development

### Running Tests

```bash
pip install pytest
PYTHONPATH=src pytest tests/ -v
```

### Code Style

The codebase uses type hints throughout and follows standard Python conventions. All public functions have docstrings with Args/Returns documentation.

---

## References

- [TorchServe Documentation](https://pytorch.org/serve/)
- [TorchServe GitHub Repository](https://github.com/pytorch/serve)
- [Model Archiver README](https://github.com/pytorch/serve/tree/master/model-archiver)
- [TorchServe Management API](https://pytorch.org/serve/management_api.html)
- [TorchServe Custom Handlers Guide](https://pytorch.org/serve/custom_service.html)

---

## License

This project is licensed under the Apache License 2.0.
