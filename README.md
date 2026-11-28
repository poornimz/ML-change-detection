# Multimodal EO-SAR Binary Change Detection Pipeline

This repository contains a complete, production-grade PyTorch pipeline for binary change detection in co-registered pre-event Electro-Optical (EO) RGB and post-event Synthetic Aperture Radar (SAR) backscatter image pairs. 

---

## 🎯 Task & Pipeline Overview

Binary Change Detection identifies areas of structural damage/change between two timestamps. Because disasters or land shifts can obscure optical visibility (clouds, smoke, night), integrating **SAR backscatter** with **EO imagery** provides a robust, weather-independent disaster response mapping.

### Key Implementation Details:
1. **Label Remapping**: Original target annotations `[0, 1, 2, 3]` are mapped pre-training and during validation/evaluation:
   - `0` (Background) & `1` (Intact) $\rightarrow$ `0` (No-Change)
   - `2` (Damaged) & `3` (Destroyed) $\rightarrow$ `1` (Change)
2. **Multimodal Fusion**:
   - **Early Fusion (Default)**: Concatenates the pre-event EO (3 channels RGB) and post-event SAR (1 channel) along the channel dimension. The encoder is initialized with ImageNet weights, and its first convolution layer is automatically patched to accept 4 input channels.
   - **Siamese Fusion (Siam-Diff)**: Passes pre-event EO (3 channels) and post-event SAR (replicated to 3 channels) through a shared weight encoder. It computes the absolute feature differences at multiple resolution scales and decodes them via skip connections.
3. **Imbalance Mitigation**: Incorporates a weighted composite loss combining **Weighted BCE Loss** (to penalize false negatives on the minority change pixels) and **Dice Loss** (to optimize spatial overlap).
4. **Hardware Optimization**: Implements automatic mixed-precision training (`torch.amp`) and gradient accumulation to ensure memory efficiency on standard consumer GPUs (like the GTX 1070 with 8GB VRAM).

---

## 📁 Repository Architecture

```
cd/
│── configs/
│   └── config.yaml          # Hyperparameters, directories, loss weights, and model choices
│── dataset/
│   └── dataloader.py        # PyTorch Dataset, label remapping, and Albumentations augmentations
│── models/
│   └── change_detector.py   # Early-Fusion and Siamese (Siam-Diff) model definitions
│── utils/
│   ├── metrics.py           # Pixel-level tracker (IoU, Precision, Recall, F1, Confusion Matrix)
│   └── logger.py            # Console/File logging and checkpoint saving/loading utilities
│── train.py                 # Training script with validation loops, saving best checkpoint
│── eval.py                  # Standalone test split evaluator and qualitative visualizer
│── requirements.txt         # Pinned python dependencies
└── README.md                # Submission-ready documentation
```

---

## 🛠️ Environment Setup

Ensure you have python 3.8+ installed (tested on Python 3.11.7).

### Using Virtualenv (venv)
```bash
# Create a virtual environment
python -m venv venv

# Activate the virtual environment
# On Windows:
venv\Scripts\activate
# On Linux/macOS:
source venv/bin/activate

# Install dependencies
pip install -r requirements.txt
```

### Using Conda
```bash
# Create conda environment
conda create -n model python=3.11 -y

# Activate environment
conda activate model 

# Install dependencies
pip install -r requirements.txt
```

---

## 🚀 Execution Guide

### 1. Training the Model
To start training the model with parameters specified in `configs/config.yaml`, run:
```bash
python train.py --config configs/config.yaml
```
You can override specific parameters from the command line:
```bash
python train.py --config configs/config.yaml --epochs 15 --batch_size 8 --lr 3.0e-4
```

*Training checkpoints (`best_model.pth` and `latest_model.pth`) and validation logging logs will be saved to the `checkpoints/` directory defined in the config.*

### 2. Evaluating on the Test Split
To evaluate the trained model on the test split, generate metrics, confusion matrix, and qualitative validation plots:
```bash
python eval.py --data_path /path/to/test --weights checkpoints/best_model.pth --output_dir eval_results
```
For example, using the default folder paths in the workspace:
```bash
python eval.py --data_path "../test/test" --weights "checkpoints/best_model.pth" --output_dir "eval_results"
```

*This command generates:*
- Consolidated metrics (IoU, F1-Score, Precision, Recall) printed to terminal and saved in `eval_results/eval.log`.
- `eval_results/confusion_matrix.png` detailing pixel-level predictions.
- 3 **Success Modes** (highest IoU samples) saved as `success_mode_[1-3]_[filename].png`.
- 3 **Failure Modes** (lowest IoU samples) saved as `failure_mode_[1-3]_[filename].png`.

---

## 📊 Experimental Results

Below are the benchmark metrics obtained from pipeline execution.

### Model Details
- **Architecture**: Unet
- **Backbone**: ResNet-34 (Pretrained on ImageNet)
- **Input Resolution**: $512 \times 512$
- **Loss Function**: Weighted BCE (pos_weight = 2.0) + Dice Loss

### Metric Breakdown (Strictly evaluated on Class 1 - Change)

| Split | Loss | IoU (Change) | F1-Score | Precision | Recall |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Validation** | 1.0690 | 0.1198 | 0.2139 | 0.4127 | 0.1444 |
| **Test (Placeholder)** | *[Value]* | *[Value]* | *[Value]* | *[Value]* | *[Value]* |

### Validation Confusion Matrix
```
[[85,233,818 (TN),   395,821 (FP)]
 [ 1,648,316 (FN),   278,141 (TP)]]
```

*Note: The model weights checkpoint is saved at `checkpoints/best_model.pth`.*

---

## 💾 Model Download Link
- [Download Trained Weights Checkpoint (Placeholder)](https://github.com/your-username/cd/releases/download/v1.0.0/best_model.pth)

---

## 📝 Technical Report Outline & Draft Guideline

Below is the proposed outline for compiling the Technical Report PDF for this task.

### 1. Abstract
Brief summary of the multimodal change detection problem, the challenges of EO and SAR integration, our proposed pipeline design (Unet + ResNet34 with Early Fusion), and key results showing the effectiveness of class imbalance handling.

### 2. Introduction & Literature Survey
- **Disaster Response & Change Detection**: The vital role of remote sensing in damage mapping.
- **Multimodal Advantages**: Why combining optical EO (rich texture, color) and SAR (microwave backscatter, cloud penetration) is superior to single-modality networks.
- **Related Works**: Review of Siamese networks, Early-Fusion vs Late-Fusion, and attention mechanisms in remote sensing change detection.

### 3. Methodology
- **Data Preprocessing**: Label remapping formulation, resizing, and Albumentations augmentations.
- **Model Architecture**:
  - Deep explanation of the Early-Fusion strategy (4-channel input feeding a modified ResNet-34 encoder).
  - Description of the Siam-Diff Siamese network (shared backbone, feature subtraction).
- **Loss Formulation**: The mathematical derivation of BCE and Dice Loss combination to combat pixel-level class imbalances.

### 4. Experimental Setup & Results
- **Parameters**: LR, epochs, batch sizes, and data splits.
- **Evaluation Metrics**: Pixel-level confusion matrix analysis, IoU, Precision, Recall, and F1.
- **Qualitative Analysis**: Highlighting success modes (where the model correctly localized structural collapse) and failure modes (false alarms due to shadow effects or sensor angle mismatches).

### 5. Discussion & Future Work
- **Limitations**: Sensor alignment/co-registration errors, resolution mismatches between EO and SAR.
- **Future Directions**:
  - Incorporating Cross-Attention blocks to align spatial features between optical and microwave domains.
  - Using semi-supervised learning to leverage unlabelled pre/post-event imagery.
  - Adding Temporal Transformer encoders to learn long-term sequences.
