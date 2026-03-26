# Currency Recognition Web App

Rails 7.1 web application for the MSc AI dissertation project.

## Quick Start

### 1. Train the model (Python)

```bash
cd ml_training
pip install -r requirements.txt
python download_datasets.py   # configure ~/.kaggle/kaggle.json first
python train.py               # trains all 3 architectures, picks best
python app.py                 # starts Flask API on port 5001
```

### 2. Start the Rails app (Ruby 3.3.4)

```bash
cd currency_recognition_app
bundle install
bin/rails server              # starts on port 3000
```

Open http://localhost:3000

## Architecture

```
Browser (Rails app :3000)  →  POST /currencies/predict  →  Python Flask API :5001
                                                          ↓
                                                   ResNet-50 / MobileNetV3 model
                                                   + Grad-CAM heatmap
                                                          ↓
                                               JSON { prediction, confidence, gradcam_b64 }
```
