from flask import Flask, render_template, request, url_for
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing import image
import numpy as np
import json
import os

# Load model + labels
MODEL_PATH = "flower_cnn_final.h5"
LABELS_PATH = "labels.json"

model = load_model(MODEL_PATH)
with open(LABELS_PATH, "r") as f:
    class_labels = json.load(f)

# ⚠️ IMG_SIZE phải giống khi train
IMG_SIZE = (128, 128)

# Fun facts cho mỗi loại hoa
flower_facts = {
    "daisy": "Tên 'daisy' xuất phát từ 'day’s eye' vì cánh hoa mở ra khi có nắng.",
    "dandelion": "Bồ công anh có thể ăn được, chứa nhiều vitamin A, C và K.",
    "sunflower": "Hoa hướng dương non có thể xoay theo hướng mặt trời.",
    "tulip": "Tulip từng gây ra 'Tulip Mania' ở Hà Lan thế kỷ 17.",
    "rose": "Hoa hồng có hơn 300 loài và là biểu tượng của tình yêu."
}

def predict_img(path):
    img = image.load_img(path, target_size=IMG_SIZE)
    x = np.expand_dims(image.img_to_array(img) / 255.0, axis=0)
    probs = model.predict(x, verbose=0)[0]

    # Lấy top-1
    idx = int(np.argmax(probs))
    label = class_labels[idx]
    conf = probs[idx] * 100

    # Trả về full probs
    prob_list = [
        {"label": class_labels[i], "conf": f"{probs[i]*100:.2f}%"}
        for i in range(len(class_labels))
    ]

    return label, conf, prob_list

app = Flask(__name__)

@app.route("/", methods=["GET", "POST"])
def index():
    result = None
    if request.method == "POST":
        if "file" not in request.files:
            return render_template("index.html", result=None)
        file = request.files["file"]
        if file.filename == "":
            return render_template("index.html", result=None)

        # Lưu ảnh vào static/
        filename = file.filename
        filepath = os.path.join("static", filename)
        file.save(filepath)

        # Dự đoán
        label, conf, probs = predict_img(filepath)
        fact = flower_facts.get(label, "No fun fact available.")
        result = {
            "label": label,
            "conf": f"{conf:.2f}%",
            "fact": fact,
            "img": filename,
            "probs": probs
        }

    return render_template("index.html", result=result)

if __name__ == "__main__":
    app.run(debug=True)
