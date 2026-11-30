# Detecting Ovarian Cyst Using Image Processing

A Flask web app that detects ovarian cysts (PCOS-related findings) in ultrasound images using image processing and deep learning. An uploaded image is preprocessed with OpenCV (resized to 224x224 and normalised) and classified by a trained DenseNet121 model (TensorFlow/Keras) as `infected` or `notinfected`. The result is shown with a confidence score and a bar chart.

> **Disclaimer:** This is an educational project. It is not a medical diagnosis tool and must not replace evaluation by a qualified doctor.

## Features

- Upload an ultrasound image through a web interface
- OpenCV-based image preprocessing
- Deep learning classification with DenseNet121
- Confidence percentage and chart for each prediction

## Project structure

```
final_model/   trained models (.h5); the app loads DenseNet121_best.h5
scripts/       data preprocessing and augmentation scripts
web/           Flask app (app.py), templates and static files
test_images/   place sample images here
```

## Tech stack

Python, Flask, TensorFlow/Keras, OpenCV, NumPy, scikit-learn, Matplotlib

## Run locally

```bash
python -m venv venv
venv\Scripts\activate        # Windows  (macOS/Linux: source venv/bin/activate)
pip install -r requirements.txt
pip install psutil
cd web
python app.py
```

Then open http://127.0.0.1:5000/

Python 3.9 to 3.12 is required (the project was built with 3.10). If scikit-learn fails to install, see `fix.txt`.

