# =============================================================
#                 SMARTDESK COMPLETE BACKEND MODULE
# =============================================================
"""
Requirements:
pip install flask tensorflow joblib numpy opencv-python fer scikit-learn
"""

import os
import json
import cv2
import numpy as np
from datetime import datetime
from flask import Flask, request, jsonify, Response, render_template, render_template_string, session
from flask_cors import CORS
from tensorflow.keras.models import load_model
import joblib
from fer import FER
from openai import AzureOpenAI

# =============================================================
#                   FLASK APPLICATION ROUTES
# =============================================================

app = Flask(__name__)
CORS(app)
app.secret_key = os.urandom(24)

# ----------------------
# HOME ROUTE
# ----------------------
@app.route("/", methods=["GET"])
def home():
    return render_template_string("""
    <h1>SmartDesk Dashboard</h1>
    <ul>
        <li><a href="/chatbot">Chatbot</a></li>
        <li><a href="/camera">Camera</a></li>
        <li><a href="/predict_all">Test Predict All (POST via Postman)</a></li>
        <li><a href="/predict_stress">Test Stress (POST)</a></li>
        <li><a href="/predict_posture">Test Posture (POST)</a></li>
    </ul>
    """)

@app.route("/api", methods=["GET","POST"])
def api_status():
    return jsonify({"status": "SmartDesk API running", "version": "1.0"})

# =============================================================
#                   LOAD PRE-TRAINED MODELS
# =============================================================

# Paths
LSTM_MODEL_PATH = "stress_models/lstm_stress_multiclass.h5"
SCALER_PATH = "stress_models/scaler.joblib"
ENCODER_PATH = "stress_models/label_encoder.joblib"
FEATURE_JSON = "stress_models/feature_names.json"
SEQ_LENGTH_FILE = "stress_models/seq_length.txt"

POSTURE_MODEL_PATH = "models_posture/posture_model.joblib"
POSTURE_SCALER_PATH = "models_posture/posture_scaler.joblib"

# Load models
lstm_model = load_model(LSTM_MODEL_PATH)
scaler = joblib.load(SCALER_PATH)
label_encoder = joblib.load(ENCODER_PATH)
posture_model = joblib.load(POSTURE_MODEL_PATH)
posture_scaler = joblib.load(POSTURE_SCALER_PATH)

# Load feature names
with open(FEATURE_JSON) as f:
    FEATURE_NAMES = json.load(f)

# Load sequence length
with open(SEQ_LENGTH_FILE, "r", encoding="utf-8") as f:
    raw = f.read().strip()
try:
    SEQ_LENGTH = int(raw)
except Exception as e:
    raise RuntimeError(f"Could not parse sequence length from {SEQ_LENGTH_FILE}: '{raw}'")

n_features = len(FEATURE_NAMES)

# =============================================================
#                   EMOTION RECOGNITION WEBCAM
# =============================================================
camera = cv2.VideoCapture(0)
detector = FER(mtcnn=True)

def predict_emotion():
    ret, frame = camera.read()
    if not ret:
        return {"emotion": "Unknown", "score": 0.0}
    top = detector.top_emotion(frame)
    if top is None:
        return {"emotion": "Unknown", "score": 0.0}
    emotion, score = top
    score_val = 0.0 if score is None else float(score)
    return {"emotion": emotion, "score": score_val}

# =============================================================
#                   LSTM SEQUENCE PREPROCESSOR
# =============================================================
def preprocess_sequence(sequence_input, expected_len=SEQ_LENGTH, n_features=n_features):
    if isinstance(sequence_input, str):
        seq = np.array([float(x.strip()) for x in sequence_input.split(",")])
    elif isinstance(sequence_input, list):
        seq = np.array(sequence_input, dtype=float)
    else:
        raise ValueError("Sequence must be list or comma-separated string.")

    total_len = expected_len * n_features
    if len(seq) < total_len:
        seq = np.pad(seq, (0, total_len - len(seq)), mode='constant')
    elif len(seq) > total_len:
        seq = seq[:total_len]

    seq = seq.reshape(1, expected_len, n_features)
    seq = scaler.transform(seq.reshape(-1, n_features)).reshape(1, expected_len, n_features)
    return seq

# =============================================================
#                   STRESS PREDICTION ROUTE
# =============================================================
@app.route("/predict_stress", methods=["POST"])
def predict_stress_route():
    try:
        data = request.get_json() if request.is_json else request.form.to_dict()
        if not data or "sequence" not in data:
            return jsonify({"error": "Missing 'sequence'"}), 400

        seq_input = data["sequence"]
        seq = preprocess_sequence(seq_input)
        preds = lstm_model.predict(seq)
        idx = int(np.argmax(preds[0]))
        label = label_encoder.inverse_transform([idx])[0]

        return jsonify({
            "predicted_stress": label,
            "class_index": idx,
            "probabilities": preds[0].tolist()
        })
    except Exception as e:
        return jsonify({"error": str(e)}), 500

# =============================================================
#                   POSTURE PREDICTION ROUTE
# =============================================================
@app.route("/predict_posture", methods=["POST"])
def predict_posture_route():
    try:
        data = request.get_json() if request.is_json else request.form.to_dict()
        if not data:
            return jsonify({"error": "No input received"}), 400

        sex = 1 if data.get("SEX", "M") == "M" else 0
        activity_map = {"Low":0,"Moderate":1,"High":2}
        activity = activity_map.get(data.get("ACTIVITY_LEVEL","Moderate"), 1)

        features = []
        for fname in FEATURE_NAMES:
            if fname.lower() == "sex":
                features.append(sex)
            elif fname.lower() == "activity_level":
                features.append(activity)
            else:
                features.append(float(data.get(fname, 0.0)))
        features = np.array([features])

        scaled = posture_scaler.transform(features)
        pred = int(posture_model.predict(scaled)[0])
        posture_map = {0:"A",1:"B",2:"C",3:"D"}
        return jsonify({"predicted_posture": posture_map.get(pred,"Unknown")})
    except Exception as e:
        return jsonify({"error": str(e)}), 500

# =============================================================
#                   FULL SMART PREDICTION
# =============================================================
@app.route("/predict_all", methods=["POST","GET"])
def predict_all_route():
    try:
        data = request.get_json() if request.is_json else request.args.to_dict()
        if not data:
            return jsonify({"error":"No input received"}), 400

        res = {}

        # Stress
        if "sequence" in data:
            try:
                X = preprocess_sequence(data["sequence"])
                preds = lstm_model.predict(X)
                idx = int(np.argmax(preds[0]))
                label = label_encoder.inverse_transform([idx])[0]
                res["stress"] = {"predicted_stress": label, "class_index": idx, "probabilities": preds[0].tolist()}
            except Exception as e:
                res["stress"] = {"error": str(e)}

        # Posture
        if "posture_data" in data:
            p = data["posture_data"]
            if isinstance(p, str):
                p = json.loads(p)
            features = []
            sex = 1 if p.get("SEX","M")=="M" else 0
            activity_map = {"Low":0,"Moderate":1,"High":2}
            activity = activity_map.get(p.get("ACTIVITY_LEVEL","Moderate"),1)
            for fname in FEATURE_NAMES:
                if fname.lower() == "sex":
                    features.append(sex)
                elif fname.lower() == "activity_level":
                    features.append(activity)
                else:
                    features.append(float(p.get(fname,0.0)))
            features = np.array([features])
            try:
                scaled = posture_scaler.transform(features)
                pred = int(posture_model.predict(scaled)[0])
                posture_map = {0:"A",1:"B",2:"C",3:"D"}
                res["posture"] = {"predicted_posture": posture_map.get(pred,"Unknown")}
            except Exception as e:
                res["posture"] = {"error": str(e)}

        # Emotion
        try:
            res["emotion"] = predict_emotion()
        except Exception as e:
            res["emotion"] = {"error": str(e)}

        # User State & Recommendations
        stress_label = res.get("stress", {}).get("predicted_stress","low")
        emotion_label = res.get("emotion", {}).get("emotion","neutral")
        posture_label = res.get("posture", {}).get("predicted_posture","A")
        user_state = classify_user_state(stress_label, emotion_label, posture_label)
        res["user_state"] = user_state
        res["recommendations"] = generate_recommendations(user_state)

        return jsonify(res)
    except Exception as e:
        return jsonify({"error": str(e)}), 500

# =============================================================
#                 ROUTE DASHBOARD / CAMERA
# =============================================================
@app.route("/camera", methods=["GET","POST"])
def camera_page():
    return render_template_string("""
    <!DOCTYPE html>
    <html>
    <head><title>SmartDesk Camera</title></head>
    <body>
        <h1>SmartDesk Camera</h1>
        <img src="{{ url_for('video_feed') }}" width="640" height="480">
    </body>
    </html>
    """)

def gen_frames():
    while True:
        success, frame = camera.read()
        if not success:
            break
        else:
            emotion_data = detector.top_emotion(frame)
            if emotion_data:
                emotion, score = emotion_data
                score_val = 0.0 if score is None else float(score)
                cv2.putText(frame, f"Emotion: {emotion} ({score_val:.2f})", 
                            (10,30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0,255,0),2)
            timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            cv2.putText(frame, timestamp, (10,60), cv2.FONT_HERSHEY_SIMPLEX,0.7,(255,255,255),2)
            ret, buffer = cv2.imencode('.jpg', frame)
            frame_bytes = buffer.tobytes()
            yield (b'--frame\r\n'
                   b'Content-Type: image/jpeg\r\n\r\n' + frame_bytes + b'\r\n')

@app.route('/video_feed')
def video_feed():
    return Response(gen_frames(), mimetype='multipart/x-mixed-replace; boundary=frame')

# =============================================================
#                AZURE OPENAI CHATBOT INTEGRATION
# =============================================================
AZURE_API_VERSION = "2024-12-01-preview"
AZURE_ENDPOINT = "https://mahmo-mhq5hs0w-eastus2.cognitiveservices.azure.com/"
AZURE_KEY = "YOUR_KEY_HERE"  # securely replace

client = AzureOpenAI(api_version=AZURE_API_VERSION, azure_endpoint=AZURE_ENDPOINT, api_key=AZURE_KEY)
deployment_name = "gpt-4.1-nano"

CHAT_PROMPT = """
You are TitanAcademy bot, a programming-only AI assistant.
Always respond in French.

Forbidden topics:
- politics, religion, psychology, medicine, social issues, news, etc.

If user asks outside programming:
"Out of domain. I only handle programming-related topics."
"""

@app.route("/chatbot", methods=["GET","POST"])
def chatbot():
    if "messages" not in session:
        session["messages"] = [{"role": "system", "content": CHAT_PROMPT}]

    if request.method == "POST":
        data = request.get_json() or request.form
        user_msg = data.get("user_input","").strip()
        if user_msg:
            session["messages"].append({"role":"user","content":user_msg})
            response = client.chat.completions.create(
                model=deployment_name,
                messages=session["messages"],
                max_completion_tokens=300,
                temperature=0.8
            )
            bot_reply = response.choices[0].message.content
            session["messages"].append({"role":"assistant","content":bot_reply})
            session.modified = True
            return jsonify({"messages": session["messages"]})
    return render_template("chatbot.html", messages=session["messages"])

# =============================================================
#                    RUN SMARTDESK API
# =============================================================
if __name__ == "__main__":
    print("="*60)
    print(" SmartDesk Dashboard Starting...")
    print("="*60)
    print(f"Dashboard: http://localhost:5000")
    print(f" Camera Feed: http://localhost:5000/camera")
    print(f" Stress API: POST http://localhost:5000/predict_stress")
    print(f" Posture API: POST http://localhost:5000/predict_posture")
    print(f" Full Analysis: POST http://localhost:5000/predict_all")
    print(f" Chatbot: http://localhost:5000/chatbot")
    print("="*60)

    app.run(debug=True, host="0.0.0.0", port=5000)
