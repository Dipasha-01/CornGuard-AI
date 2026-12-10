
# CornGuard AI – Smart Corn Leaf Disease Detection

## Overview
CornGuard AI is a deep learning-based web application that detects diseases in corn leaves from uploaded images. It uses a fine-tuned MobileNetV2 model to classify images into four categories and provides general management recommendations.

## Features
- Corn leaf disease classification.
- Supports four categories:
  - Blight
  - Common Rust
  - Gray Leaf Spot
  - Healthy
- Prediction confidence display.
- Grad-CAM visualization to highlight image regions that influenced the prediction.
- General disease management recommendations.
- Web interface connected to a FastAPI backend.

## Model
- Architecture: MobileNetV2
- Approach: Transfer learning and fine-tuning
- Input image size: 224 × 224
- Number of classes: 4
- Test accuracy: 94.11%

The reported test accuracy is based on the project's held-out test set. Model predictions are not a substitute for expert agricultural diagnosis.

## Technologies Used
- Python
- TensorFlow
- Keras
- MobileNetV2
- Grad-CAM
- FastAPI
- HTML
- CSS
- JavaScript

## Project Structure
```text
Smart-Corn-Leaf-Disease-Detection/
├── app/
│   └── api.py
├── models/
│   └── mobilenetv2_finetuned.keras
├── src/
│   ├── predict.py
│   ├── grad_cam.py
│   └── split_dataset.py
├── cld.html
├── requirements.txt
├── README.md
└── .gitignore
```

## Installation and Setup

### 1. Clone the repository
```bash
git clone https://github.com/Dipasha-01/CornGuard-AI.git
cd CornGuard-AI
```

### 2. Create a virtual environment
```bash
python -m venv .venv
```

### 3. Activate the environment (Windows PowerShell)
```powershell
.venv\Scripts\Activate.ps1
```

### 4. Install dependencies
```bash
pip install -r requirements.txt
```

### 5. Run the FastAPI backend
```bash
python -m uvicorn app.api:app --reload --host 127.0.0.1 --port 8000
```

### 6. Open the frontend
Open `cld.html` using VS Code Live Server.

The frontend communicates with the backend at:
`http://127.0.0.1:8000`

API documentation:
`http://127.0.0.1:8000/docs`

## Model Performance
Test accuracy: 94.11%

The model was evaluated on a held-out test set of 628 images.

## Disclaimer
CornGuard AI is an educational project. Predictions and recommendations are intended for preliminary screening and learning purposes. Always consult an agricultural expert for confirmation and treatment decisions.
