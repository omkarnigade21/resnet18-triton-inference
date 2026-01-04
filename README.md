# ResNet18 Triton Inference

This repository demonstrates **production-grade image inference** using  
**TensorRT + NVIDIA Triton Inference Server** with a ResNet18 model.

## Project Structure

.
├── client

│ ├── triton_infer.py # Triton HTTP client for inference

│ ├── params.yaml # Inference configuration

│ ├── imagenet_classes.txt # ImageNet labels

│ ├── input_images/ # Input images (ignored in git)

│ └── output_images/ # Output images (ignored in git)

│
└── model_repository

└── resnet18

├── config.pbtxt # Triton model config

└── 1

└── model.plan # TensorRT engine (NOT committed)



## Requirements

- NVIDIA GPU
- Docker
- NVIDIA Container Toolkit
- TensorRT Engine built for target GPU
- Triton Server 23.08+

## Running Triton Server

```bash
docker run --gpus all --rm \
  -p 8000:8000 -p 8001:8001 -p 8002:8002 \
  -v $(pwd)/model_repository:/models \
  nvcr.io/nvidia/tritonserver:23.08-py3 \
  tritonserver --model-repository=/models


## Running Client Inference

cd client
python triton_infer.py



## Notes

model.plan is GPU-specific and should be rebuilt per deployment.

This setup supports dynamic batching and scalable inference.

## Author

Omkar Nigade
