import logging
from flask import Flask, render_template, request
from tensorflow.keras.models import load_model
from image_preprocess import preprocess
from werkzeug.utils import secure_filename
import os
import numpy as np
import threading
import time
import webbrowser
from threading import Timer
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

# ------------------------------------------------------------
# Logging configuration
# ------------------------------------------------------------
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

# ------------------------------------------------------------
# Load best trained model
# ------------------------------------------------------------
logger.info("Loading best transfer model...")
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "..", "final_model", "DenseNet121_best.h5")
model = load_model(MODEL_PATH, compile=False)
logger.info("Best transfer model loaded successfully.")

# ------------------------------------------------------------
# Flask App
# ------------------------------------------------------------
app = Flask(__name__, static_url_path='/static')

def delete_files_after_delay(files, delay=60):
    """Delete files after a specified delay."""
    logger.info(f"Scheduled file deletion in {delay} seconds for: {files}")
    time.sleep(delay)
    for file in files:
        if os.path.exists(file):
            os.remove(file)
            logger.info(f"Deleted file: {file}")

# ------------------------------------------------------------
# Routes
# ------------------------------------------------------------
@app.route('/')
def home():
    return render_template('home.html')

@app.route('/predict', methods=['POST', 'GET'])
def predict():
    try:
        logger.info("Received request...")

        if request.method == 'GET':
            logger.info("GET request received. Rendering predict.html.")
            return render_template('predict.html')

        elif request.method == 'POST':
            logger.info("POST request received. Processing image.")
            imagefile = request.files.get('imagefile')

            if not imagefile or imagefile.filename == '':
                logger.warning("No file selected by the user.")
                return render_template('predict.html', prediction='No file selected', image=None)

            # Save uploaded image (filename sanitized to avoid path traversal)
            safe_filename = secure_filename(imagefile.filename)
            image_dir = os.path.join(app.root_path, 'static', 'images')
            os.makedirs(image_dir, exist_ok=True)
            image_path = os.path.join(image_dir, safe_filename)
            logger.info(f"Saving uploaded image to: {image_path}")
            imagefile.save(image_path)

            try:
                # Preprocess image
                logger.info("Preprocessing the image...")
                X = preprocess(image_path)   # must return shape (1, h, w, c)
                logger.info("Preprocessing completed.")

                # Correct label mapping
                encode_label = {0: "infected", 1: "notinfected"}

                # Prediction
                logger.info("Making predictions...")
                Y_pred = model.predict(X)

                if len(Y_pred.shape) == 1 or Y_pred.shape[1] == 1:
                    # Binary (sigmoid)
                    Y_pred_index = int(Y_pred[0][0] > 0.5)
                    probability_value = float(Y_pred[0][0] * 100 if Y_pred_index == 1 else (1 - Y_pred[0][0]) * 100)
                    probabilities = [100 - Y_pred[0][0] * 100, Y_pred[0][0] * 100]
                else:
                    # Softmax with 2 outputs
                    Y_pred_index = int(np.argmax(Y_pred, axis=1)[0])
                    probability_value = float(np.max(Y_pred) * 100)
                    probabilities = Y_pred[0] * 100

                classification = f"{encode_label[Y_pred_index]} ({probability_value:.2f}%)"
                logger.info(f"Prediction completed: {classification}")

                # Generate confidence chart
                classes = list(encode_label.values())
                plt.figure(figsize=(8, 5))
                bars = plt.bar(classes, probabilities, color=['red', 'green'])
                for bar in bars:
                    yval = bar.get_height()
                    plt.text(bar.get_x() + bar.get_width() / 2, yval + 2,
                             f'{yval:.1f}%', ha='center', va='bottom')
                plt.ylim(0, 100)
                plt.xlabel('Classes')
                plt.ylabel('Confidence Level (%)')
                plt.title('Confidence Level for Each Class')

                chart_path = os.path.join(image_dir, 'chart.png')
                plt.savefig(chart_path)
                plt.close()
                logger.info(f"Chart saved to: {chart_path}")

                response = render_template(
                    'predict.html',
                    prediction=classification,
                    image=safe_filename,
                    chart=f'images/chart.png'
                )

                # Auto-delete temp files
                files_to_delete = [image_path, chart_path]
                threading.Thread(target=delete_files_after_delay, args=(files_to_delete, 60)).start()

                return response

            except Exception as e:
                logger.error(f"Error during prediction: {str(e)}", exc_info=True)
                if os.path.exists(image_path):
                    os.remove(image_path)
                return render_template('predict.html', prediction=f"Error: {str(e)}", image=None)

    except Exception as e:
        logger.critical(f"Unexpected error: {str(e)}", exc_info=True)
        return f"Unexpected error: {str(e)}", 500

# ------------------------------------------------------------
# Auto-open the website in the default browser
# ------------------------------------------------------------
def open_browser():
    """Open the site in the user's default browser shortly after the server starts."""
    webbrowser.open_new("http://127.0.0.1:5000/")

# ------------------------------------------------------------
# Run app
# ------------------------------------------------------------
if __name__ == "__main__":
    # Only open the browser once, not on every reloader restart
    # (Flask's debug reloader launches the process twice; this env var
    # is only set on the actual running instance, not the reloader parent).
    if os.environ.get("WERKZEUG_RUN_MAIN") == "true" or not app.debug:
        Timer(1, open_browser).start()

    app.run(port=5000, debug=True)
