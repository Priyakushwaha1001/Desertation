# Multi-Currency Banknote Recognition Using Deep Learning 

# overview

This project presents an end-to-end deep learning solution for automated banknote recognition across multiple currencies. The system classifies 34 banknote denominations from USD, GBP, EUR, INR, and other currencies using state-of-the-art convolutional neural networks and transfer learning techniques.

Developed as an individual MSc Artificial Intelligence dissertation project at the University of East London.

## Key Features

* Multi-currency banknote classification
* 34 denomination classes
* Deep learning-based image recognition
* Grad-CAM explainability visualization
* Flask REST API integration
* Dockerized deployment
* Real-time web interface
* Accessibility-focused design

## Dataset

* Total Images: 14,382
* Training Images: 10,067
* Validation Images: 2,157
* Test Images: 2,158
* Multiple currencies and denominations
* Data augmentation applied for robustness

## Models Evaluated

## ResNet-50

* Accuracy: 91.7%
* Best overall performance

## EfficientNet-B4

* Competitive performance with reduced parameters

## MobileNetV3

* Optimized for mobile deployment
* Fast inference speed

  ## Results

  Metric                       Value

  Accuracy                     91.7%
  Macro F1 Score               0.961
  API Response Time            52 ms
  Mobile Inference Time        22.6 ms
  Live Smartphone Test         9/10 Correct

 ## System Architecture

User Upload Image
↓
Web Interface (Ruby on Rails)
↓
Flask API
↓
Deep Learning Model
↓
Grad-CAM Visualization
↓
Prediction Results

## Technology Stack

## Machine Learning

* Python
* PyTorch
* Transfer Learning
* Computer Vision
* Grad-CAM

## Backend

* Flask
* REST API

## Frontend

* Ruby on Rails
* HTML
* CSS

## Deployment

* Docker
* GitHub

## Project Structure

ml_training/
public/
scripts/
tests/
Dockerfile
README.md

## Installation

git clone <repository-url>

pip install -r requirements.txt

python train.py

python app.py

<img width="1129" height="1754" alt="image" src="https://github.com/user-attachments/assets/b4f10ec0-89c5-4d7e-9113-e91095bc30fc" />

## Quick Start

### Train the model (Python)

```bash
cd ml_training
pip install -r requirements.txt
python download_datasets.py   # configure ~/.kaggle/kaggle.json first
python train.py               # trains all 3 architectures, picks best
python app.py                 # starts Flask API on port 5001
```

### Start the Rails app (Ruby 3.3.4)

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

## Author

## Priya Lalbahadur Kushwaha

MSc Artificial Intelligence
University of East London

Dissertation

This project was developed as part of the MSc Artificial Intelligence dissertation and demonstrates practical implementation of Machine Learning, Deep Learning, Explainable AI, Computer Vision, and Model Deployment techniques.

Rails 7.1 web application for the MSc AI dissertation project.


