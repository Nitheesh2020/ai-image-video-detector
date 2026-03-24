from flask import Flask, render_template, request, redirect, url_for, session
import os
import cv2
from PIL import Image
import random

# ----------------- Lightweight AI Detection -----------------
def ai_detection(image_path):
    img = cv2.imread(image_path)

    if img is None:
        return "Error", 0

    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    # Simple logic to simulate AI detection
    brightness = gray.mean()

    if brightness > 120:
        prediction = "AI Generated"
        confidence = random.randint(75, 95)
    else:
        prediction = "Human Made"
        confidence = random.randint(70, 90)

    return prediction, confidence


# ----------------- Video frame extraction -----------------
def extract_frames(video_path, output_folder):
    if not os.path.exists(output_folder):
        os.makedirs(output_folder)

    cap = cv2.VideoCapture(video_path)
    frame_count = 0
    fps = cap.get(cv2.CAP_PROP_FPS)
    success, frame = cap.read()

    while success:
        if frame_count % max(1, int(fps)) == 0:
            frame_filename = os.path.join(output_folder, f"frame_{frame_count}.jpg")
            cv2.imwrite(frame_filename, frame)
        frame_count += 1
        success, frame = cap.read()

    cap.release()
    return frame_count


# ----------------- Flask setup -----------------
app = Flask(__name__)
app.secret_key = "supersecretkey"

UPLOAD_FOLDER = "uploads"
os.makedirs(UPLOAD_FOLDER, exist_ok=True)
app.config["UPLOAD_FOLDER"] = UPLOAD_FOLDER

IMAGE_EXTENSIONS = ['.jpg', '.jpeg', '.png', '.bmp']
VIDEO_EXTENSIONS = ['.mp4', '.avi', '.mov', '.mkv']


# ----------------- Routes -----------------
@app.route("/", methods=["GET", "POST"])
def index():

    if request.method == "POST":
        file = request.files.get("file")
        if not file or file.filename == "":
            return redirect(url_for("index"))

        filename = file.filename
        ext = os.path.splitext(filename)[1].lower()
        file_path = os.path.join(app.config["UPLOAD_FOLDER"], filename)
        file.save(file_path)

        file_type = None
        prediction = None
        confidence = None

        if ext in IMAGE_EXTENSIONS:
            file_type = "Image"
            prediction, confidence = ai_detection(file_path)

        elif ext in VIDEO_EXTENSIONS:
            file_type = "Video"
            video_folder = os.path.join(
                app.config["UPLOAD_FOLDER"],
                os.path.splitext(filename)[0]
            )

            total_frames = extract_frames(file_path, video_folder)
            file_type += f" (Frames extracted: {total_frames})"

            predictions = []
            confidences = []

            frame_files = sorted(os.listdir(video_folder))
            for i, frame_file in enumerate(frame_files):
                if i % 2 == 0:
                    frame_path = os.path.join(video_folder, frame_file)
                    p, c = ai_detection(frame_path)
                    predictions.append(p)
                    confidences.append(c)

            if predictions.count("AI Generated") > predictions.count("Human Made"):
                prediction = "AI Generated"
            else:
                prediction = "Human Made"

            confidence = int(sum(confidences) / len(confidences)) if confidences else 0

        else:
            file_type = "Unknown file type"

        session["result"] = {
            "file_type": file_type,
            "prediction": prediction,
            "confidence": confidence
        }

        return redirect(url_for("index"))

    result = session.pop("result", None)

    return render_template(
        "index.html",
        file_type=result["file_type"] if result else None,
        prediction=result["prediction"] if result else None,
        confidence=result["confidence"] if result else None
    )


# ----------------- Run server -----------------
if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    app.run(host="0.0.0.0", port=port)