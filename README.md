# 🌊 Splash Detection - Complete Pipeline

Advanced splash detection system with PyTorch U-Net, CVAT integration, and domain adaptation capabilities.

## 📊 Performance
- **Final Model**: 89.66% Dice Score (professional-grade accuracy)
- **Architecture**: U-Net with ResNet34 encoder
- **Optimization**: Apple M4 MPS with mixed precision training
- **Domain Adaptation**: Indoor/outdoor robustness

## 🚀 Key Scripts

### 1. `outdoor_finetune_pipeline.py` - **MAIN PIPELINE** ⭐
Complete domain adaptation pipeline with interactive controls:
- 🎬 Raw video processing with auto-labeling (90-95% confidence)
- 🎯 Domain-specific augmentations for outdoor robustness  
- 🏋️ Progressive fine-tuning with indoor knowledge preservation
- 📊 Real-time performance monitoring and analysis
- ⏸️ Interactive pause/resume controls between phases
- 🔄 CVAT-compatible XML annotation generation
- 📈 Comprehensive statistics and breakdown

```bash
python3 outdoor_finetune_pipeline.py \
    --videos ./outdoor_videos \
    --model checkpoints/final_finetune_epoch_02.pt \
    --indoor-data ./auto_labels \
    --confidence 0.95 \
    --epochs 5
```

### 2. `splash.py` - Auto-labeling Tool
High-confidence auto-labeling for new training data:
```bash
python3 splash.py path/to/video.mp4 --confidence 0.92
```

### 3. `final_finetune.py` - Advanced Fine-tuning
Strategic data combination with weighted training:
```bash
python3 final_finetune.py --epochs 3 --batch-size 8
```

### 4. `continue_training.py` - Streamlined Training
Simple continued training from checkpoints:
```bash
python3 continue_training.py --epochs 5
```

## 🏆 Best Model
- **File**: `checkpoints/final_finetune_epoch_02.pt` (280MB - Download separately)
- **Performance**: 89.66% Dice Score
- **Training Data**: 2,580 original + 4,974 weighted new pairs
- **Architecture**: U-Net ResNet34, 256x256 input

> **📥 Model Download**: Due to GitHub's 100MB file size limit, the trained model needs to be downloaded separately. Contact the repository owner for access to the pre-trained model file.

## 🎯 Features
- ✅ Apple M4 MPS optimization with 4-worker parallel processing
- ✅ Domain-adaptive training with weighted loss functions
- ✅ Interactive training controls (pause/resume/kill)
- ✅ CVAT serverless function integration
- ✅ Progressive domain adaptation for outdoor robustness
- ✅ Real-time performance monitoring and comprehensive analysis
- ✅ Auto-labeling with high confidence thresholds (90-95%)

## 📁 Model Checkpoints
- `final_finetune_epoch_02.pt` - **BEST MODEL** (89.66% Dice) - *Download separately*

> **Note**: Model file is 280MB and needs to be placed in the `checkpoints/` directory. Contact repository owner for access.

## 🔗 CVAT Integration
Models deployed as serverless functions accessible at:
- **URL**: http://localhost:32002
- **Status**: Production-ready with proper error handling

## 📈 Training Pipeline Evolution
1. **Initial Training**: Base model development
2. **Auto-labeled Integration**: 2,580 + 2,487 pairs → 88.44% Dice
3. **Final Fine-tuning**: Strategic weighting → 89.66% Dice  
4. **Domain Adaptation**: Outdoor robustness pipeline (current)

## 🚀 Next Steps
- Execute outdoor domain adaptation for production deployment
- Real-world testing across diverse environmental conditions
- Performance validation on handheld/mobile video scenarios

## Overview

The splash detection model is a U-Net architecture trained on diving footage to automatically detect splash areas in acrobatic diving videos. This serverless function allows you to use your trained model directly within CVAT for automated annotation.

### Apple Silicon (M4) Optimization

This implementation is specially optimized for Apple Silicon Macs using Metal Performance Shaders (MPS), providing significant performance improvements over CPU-only inference on M4 chips.

**Performance Benefits on M4:**
- ⚡ **MPS Acceleration**: Uses Apple's Metal framework for GPU acceleration
- 🧠 **Memory Efficiency**: Optimized memory management for unified memory architecture
- 🚀 **Fast Inference**: Typically 3-5x faster than CPU inference
- 🔋 **Power Efficient**: Lower power consumption compared to external GPUs

## Model Details

- **Architecture**: U-Net with ResNet34 encoder
- **Framework**: PyTorch with segmentation-models-pytorch
- **Input Size**: 512x512 pixels
- **Output**: Binary segmentation mask for splash regions
- **Model File**: `splash_model_best.pt`

## Quick Start

### 1. Prerequisites

- Docker and Docker Compose installed
- CVAT repository cloned and set up
- Your trained model file (`splash_model_best.pt`) in the `checkpoints/` directory
- For GPU support: NVIDIA drivers and Docker GPU support

### 2. Test Your Model

Before deployment, test that your model can be loaded correctly:

```bash
cd /Users/baki/max
python3 test_model_loading.py
```

### 3. Deploy to CVAT

Run the deployment script (automatically detects Apple Silicon and enables MPS):

```bash
# Automatic deployment (recommended - detects your hardware)
./deploy_splash_detection.sh

# Force specific modes:
./deploy_splash_detection.sh --gpu   # Force NVIDIA GPU
./deploy_splash_detection.sh --cpu   # Force CPU-only

# Or use the guided setup:
./setup_splash_detection.sh
```

**On Apple Silicon (M4):**
- Automatically detects MPS support
- Enables Metal Performance Shaders acceleration
- Optimizes memory usage for unified memory architecture

### 4. Use in CVAT

1. Open CVAT at `http://localhost:8080`
2. Create a new task and upload your diving videos
3. Go to **Actions** → **Run auto annotation**
4. Select **Splash Detection** from the available models
5. Configure detection parameters:
   - Confidence threshold (default: 0.5)
   - Minimum area for detections
6. Click **Submit** to start automatic annotation

## File Structure

```
max/
├── checkpoints/
│   └── splash_model_best.pt          # Your trained model
├── deploy_splash_detection.sh        # Main deployment script
├── test_model_loading.py             # Model testing script
└── README.md                         # This file

cvat/
├── serverless/
│   └── pytorch/
│       └── splash_detection/
│           ├── build.sh              # Build script
│           └── nuclio/
│               ├── main.py           # Serverless function handler
│               ├── function.yaml     # CPU configuration
│               ├── function-gpu.yaml # GPU configuration
│               └── splash_model_best.pt # Model copy
└── docker-compose.serverless.gpu.yml # GPU Docker compose override
```

## Performance

### Expected Inference Times (512x512 image)

| Platform | Device | Typical Time | Notes |
|----------|--------|--------------|-------|
| M4 Mac | MPS | ~0.1-0.2s | Recommended for Apple Silicon |
| M3/M2 Mac | MPS | ~0.2-0.4s | Good performance |
| NVIDIA RTX 4090 | CUDA | ~0.05-0.1s | Fastest option |
| NVIDIA RTX 3080 | CUDA | ~0.1-0.2s | Very good performance |
| Intel/AMD CPU | CPU | ~1-3s | Slower but functional |

### Memory Requirements

- **Apple Silicon**: 2-4GB unified memory
- **NVIDIA GPU**: 2-4GB VRAM + 2GB system RAM
- **CPU-only**: 4-6GB system RAM

## Configuration

### Model Parameters

Edit the following parameters in `nuclio/main.py` if needed:

```python
INPUT_SIZE = 512  # Model input size (must match training)
CONFIDENCE_THRESHOLD = 0.5  # Detection confidence threshold
```

### GPU Support

The deployment automatically detects GPU availability. For manual control:

- Use `./deploy_splash_detection.sh` for GPU (default)
- Use `./deploy_splash_detection.sh --cpu` for CPU-only

### Docker Configuration

GPU configuration is handled in:
- `function-gpu.yaml`: GPU-enabled serverless function
- `docker-compose.serverless.gpu.yml`: GPU Docker compose override

## Troubleshooting

### Common Issues

1. **Model loading fails**
   ```bash
   # Test model loading
   python3 test_model_loading.py
   ```

2. **GPU not detected**
   ```bash
   # Check GPU availability
   nvidia-smi
   
   # Check Docker GPU support
   docker run --rm --gpus all nvidia/cuda:11.0-base nvidia-smi
   ```

3. **Dependency issues**
   ```bash
   # Install missing dependencies
   pip3 install segmentation-models-pytorch opencv-python
   ```

### Debugging

1. **Check container logs**:
   ```bash
   docker logs splash-detection -f
   ```

2. **Test function endpoint**:
   ```bash
   curl -X POST http://localhost:8080 \
     -H "Content-Type: application/json" \
     -d '{"image": "base64_encoded_image_data"}'
   ```

3. **Monitor Nuclio dashboard**:
   Open `http://localhost:8070` to view function status

### Performance Tuning

1. **Adjust confidence threshold** in the CVAT interface or in `main.py`
2. **Modify minimum area** for filtering small detections
3. **Tune GPU memory** limits in `function-gpu.yaml`

## Model Training

If you need to retrain or modify the model:

1. Use the training pipeline in your max folder
2. Save the new model as `splash_model_best.pt`
3. Test with `test_model_loading.py`
4. Redeploy with `deploy_splash_detection.sh`

## Architecture Details

### U-Net Model
```python
model = smp.Unet(
    encoder_name='resnet34',
    encoder_weights='imagenet',
    in_channels=3,
    classes=1,
    activation=None
)
```

### Preprocessing Pipeline
1. Resize image to 512x512
2. Normalize with ImageNet statistics
3. Convert to PyTorch tensor

### Postprocessing Pipeline
1. Apply sigmoid activation
2. Resize back to original dimensions
3. Apply confidence threshold
4. Find contours and convert to CVAT polygon format

## Support

For issues related to:
- **Model training**: Check your training scripts in the max folder
- **CVAT integration**: Check CVAT documentation and logs
- **Docker/GPU**: Verify Docker and NVIDIA driver installation
- **Serverless function**: Check Nuclio dashboard and container logs

## License

Copyright (C) CVAT.ai Corporation - SPDX-License-Identifier: MIT
