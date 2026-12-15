from flask import Flask, render_template, request
import cv2
import numpy as np
import os

app = Flask(__name__)

UPLOAD_FOLDER = "static/uploads"
RESULT_FOLDER = "static/results"

os.makedirs(UPLOAD_FOLDER, exist_ok=True)
os.makedirs(RESULT_FOLDER, exist_ok=True)

# SSD Model Files
prototxt = "MobileNetSSD_deploy.prototxt"
model = "MobileNetSSD_deploy.caffemodel"

net = cv2.dnn.readNetFromCaffe(prototxt, model)

CLASSES = [
    "background", "aeroplane", "bicycle", "bird", "boat",
    "bottle", "bus", "car", "cat", "chair", "cow",
    "diningtable", "dog", "horse", "motorbike", "person",
    "pottedplant", "sheep", "sofa", "train", "tvmonitor"
]

@app.route("/", methods=["GET", "POST"])
def index():

    result_image = None

    if request.method == "POST":

        file = request.files["image"]

        if file:

            filepath = os.path.join(
                UPLOAD_FOLDER,
                file.filename
            )

            file.save(filepath)

            image = cv2.imread(filepath)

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

                    box = detections[0, 0, i, 3:7] * np.array(
                        [w, h, w, h]
                    )

                    (startX, startY, endX, endY) = box.astype("int")

                    label = f"{CLASSES[idx]} {confidence:.2f}"

                    cv2.rectangle(
                        image,
                        (startX, startY),
                        (endX, endY),
                        (0,255,0),
                        2
                    )

                    cv2.putText(
                        image,
                        label,
                        (startX, startY-10),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.5,
                        (0,255,0),
                        2
                    )

            result_image = "result_" + file.filename

            result_path = os.path.join(
                RESULT_FOLDER,
                result_image
            )

            cv2.imwrite(result_path, image)

    return render_template(
        "index.html",
        result_image=result_image
    )
@app.route("/webcam")
def webcam():

    cap = cv2.VideoCapture(0)

    while True:

        success, image = cap.read()

        if not success:
            break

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

                box = detections[0, 0, i, 3:7] * np.array(
                    [w, h, w, h]
                )

                (startX, startY, endX, endY) = box.astype("int")

                label = f"{CLASSES[idx]}"

                cv2.rectangle(
                    image,
                    (startX, startY),
                    (endX, endY),
                    (0,255,0),
                    2
                )

                cv2.putText(
                    image,
                    label,
                    (startX, startY-10),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6,
                    (0,255,0),
                    2
                )

        cv2.imshow("Live Object Detection", image)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()

    return "<h2>Webcam Closed</h2><a href='/'>Go Back</a>"


if __name__ == "__main__":
    app.run(debug=True)