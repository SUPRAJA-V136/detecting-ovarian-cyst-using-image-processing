# PCOS Ultrasound Classification

Flask web app that classifies an uploaded ultrasound image as `infected` or
`notinfected` using a trained DenseNet121 model (Keras/TensorFlow).

> **Not a medical diagnosis.** This is a research/educational project and must
> not replace evaluation by a qualified clinician.

## Structure

```
final_model/   trained models (.h5); the app loads DenseNet121_best.h5
scripts/       data preprocessing / augmentation scripts
web/           Flask app (app.py), templates and static files
test_images/   place sample images here
```

## Run locally

```bash
python -m venv venv
venv\Scripts\activate        # Windows  (macOS/Linux: source venv/bin/activate)
pip install -r requirements.txt
cd web
python app.py
```

Then open http://127.0.0.1:5000/

If scikit-learn fails to install, see `fix.txt`.
