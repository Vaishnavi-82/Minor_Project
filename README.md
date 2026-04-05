# COVID Analytics & X-Ray Detection

This is a minor project based on AI-powered chest X-ray classification using Flask and TensorFlow.

## Classes
- COVID
- Normal
- Pneumonia

## Features
- Upload chest X-ray image
- Predict disease class
- Show confidence score
- Display class-wise probability bars
- Training accuracy plot
- Confusion matrix
- Training history graph

## Project Structure
- `app.py` → Flask web application
- `train_model.py` → Model training script
- `predict.py` → Prediction logic
- `utils/preprocess.py` → Image preprocessing
- `templates/index.html` → Frontend page
- `static/style.css` → Styling
- `static/script.js` → Client-side JS
- `models/model.h5` → Trained model
- `results/` → Graphs and metrics

## How to Run

### 1. Install dependencies
```bash
pip install -r requirements.txt