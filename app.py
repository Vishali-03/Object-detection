
from flask import Flask, render_template, request, jsonify, send_file
import cv2
import numpy as np
import os
from pathlib import Path
from io import BytesIO
from werkzeug.utils import secure_filename

app = Flask(__name__)

BASE_DIR = Path(__file__).resolve().parent

UPLOAD_FOLDER = BASE_DIR / "static" / "uploads"
RESULT_FOLDER = BASE_DIR / "static" / "results"

UPLOAD_FOLDER.mkdir(parents=True, exist_ok=True)
RESULT_FOLDER.mkdir(parents=True, exist_ok=True)

# Load MobileNetSSD model
prototxt = BASE_DIR / "MobileNetSSD_deploy.prototxt"
model = BASE_DIR / "MobileNetSSD_deploy.caffemodel"

net = cv2.dnn.readNetFromCaffe(str(prototxt), str(model))

CLASSES = [
    "background", "aeroplane", "bicycle", "bird", "boat",
    "bottle", "bus", "car", "cat", "chair", "cow",
    "diningtable", "dog", "horse", "motorbike", "person",
    "pottedplant", "sheep", "sofa", "train", "tvmonitor"
]


def detect_objects(image):

    (h, w) = image.shape[:2]

    blob = cv2.dnn.blobFromImage(
        cv2.resize(image, (300, 300)),
        0.007843,
        (300, 300),
        127.5
    )

    net.setInput(blob)
    detections = net.forward()

    for i in range(detections.shape[2]):

        confidence = detections[0, 0, i, 2]

        if confidence > 0.3:

            idx = int(detections[0, 0, i, 1])

            if idx < 0 or idx >= len(CLASSES):
                continue

            box = detections[0, 0, i, 3:7] * np.array(
                [w, h, w, h]
            )

            startX, startY, endX, endY = box.astype("int")

            startX = max(0, min(startX, w - 1))
            endX = max(0, min(endX, w - 1))
            startY = max(0, min(startY, h - 1))
            endY = max(0, min(endY, h - 1))

            label = f"{CLASSES[idx]} {confidence * 100:.1f}%"

            cv2.rectangle(
                image,
                (startX, startY),
                (endX, endY),
                (0, 255, 0),
                2
            )

            cv2.putText(
                image,
                label,
                (startX, max(startY - 10, 20)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (0, 255, 0),
                2
            )

    return image


@app.route("/", methods=["GET", "POST"])
def index():

    result_image = None

    if request.method == "POST":

        file = request.files.get("image")

        if file and file.filename:

            filename = secure_filename(file.filename)

            filepath = UPLOAD_FOLDER / filename

            file.save(str(filepath))

            image = cv2.imread(str(filepath))

            if image is not None:

                image = detect_objects(image)

                result_image = "result_" + filename

                result_path = RESULT_FOLDER / result_image

                cv2.imwrite(str(result_path), image)

    return render_template(
        "index.html",
        result_image=result_image
    )


# Open browser-based webcam page
@app.route("/webcam")
def webcam():

    return render_template("webcam.html")


# Receive webcam frames from browser and detect objects
@app.route("/detect_frame", methods=["POST"])
def detect_frame():

    file = request.files.get("frame")

    if not file:
        return jsonify({"error": "No webcam frame received"}), 400

    frame_bytes = np.frombuffer(file.read(), np.uint8)

    image = cv2.imdecode(frame_bytes, cv2.IMREAD_COLOR)

    if image is None:
        return jsonify({"error": "Invalid webcam frame"}), 400

    image = detect_objects(image)

    success, encoded_image = cv2.imencode(
        ".jpg",
        image,
        [cv2.IMWRITE_JPEG_QUALITY, 75]
    )

    if not success:
        return jsonify({"error": "Frame encoding failed"}), 500

    return send_file(
        BytesIO(encoded_image.tobytes()),
        mimetype="image/jpeg"
    )


if __name__ == "__main__":
    app.run(debug=True)
