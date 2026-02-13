# ResNet Image Classifier Example

End-to-end example of deploying a pretrained ResNet-50 model with TorchServe.

## Steps

### 1. Export the model

```bash
python scripts/export_model.py --model resnet50 --output model.pt --trace
```

### 2. Create the model archive

```bash
python scripts/archive_model.py \
    --model-name resnet50 \
    --serialized-file model.pt \
    --handler examples/resnet_image_classifier/handler.py \
    --extra-files examples/resnet_image_classifier/index_to_name.json \
    --config-file examples/resnet_image_classifier/model-config.yaml \
    --export-path model_store \
    --force
```

### 3. Start TorchServe

```bash
python scripts/serve.py --model-store model_store --models resnet50=resnet50.mar
```

### 4. Run inference

```bash
# Using curl
curl -X POST http://localhost:8080/predictions/resnet50 -T cat.jpg

# Using the test script
python scripts/test_inference.py --model resnet50 --input cat.jpg
```
