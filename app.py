# =============================================================
#                 SMARTDESK COMPLETE BACKEND MODULE
# =============================================================
"""
Requirements:
pip install flask tensorflow joblib numpy opencv-python fer scikit-learn
"""

import os
import numpy as np
from flask import Flask, request, jsonify, Response, render_template, render_template_string

from tensorflow.keras.models import load_model
import joblib, json
import cv2
from fer import FER
from flask_cors import CORS
# =============================================================
#                   FLASK APPLICATION ROUTES
# =============================================================

app = Flask(__name__)

CORS(app)


app.secret_key = "your_super_secret_key_123456789"
import os
app.secret_key = os.urandom(24)


@app.route("/", methods=["GET"])
def home():

    #return render_template("dashboard.html")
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


@app.route("/api", methods=["POST","GET"])
def api_status():
    return jsonify({"status": "SmartDesk API running", "version": "1.0"})






# =============================================================
#                   LOAD PRE-TRAINED MODELS
# =============================================================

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

# Load feature list & sequence length
with open(FEATURE_JSON) as f:
    FEATURE_NAMES = json.load(f)

import os
SEQ_PATH = os.path.join("stress_models", "seq_length.txt")  # plus sûr
with open(SEQ_PATH, "r", encoding="utf-8") as f:
    raw = f.read()

# Ensure SEQ_LENGTH is available as an integer
try:
    SEQ_LENGTH = int(raw.strip())
except Exception:
    # fallback to a reasonable default or raise a clear error
    raise RuntimeError(f"Could not parse sequence length from {SEQ_PATH}: '{raw}'")

n_features = len(FEATURE_NAMES)


# =============================================================
#                   EMOTION RECOGNITION WEBCAM
# =============================================================

camera = cv2.VideoCapture(0)
detector = FER(mtcnn=True)

def predict_emotion():
    """
    Capture webcam → retourne emotion + score.
    """
    ret, frame = camera.read()
    if not ret:
        return {"emotion": "Unknown", "score": 0.0}

    top = detector.top_emotion(frame)
    if top is None:
        return {"emotion": "Unknown", "score": 0.0}

    emotion, score = top
    # Protect against detectors that return None for score
    try:
        score_val = 0.0 if score is None else float(score)
    except Exception:
        score_val = 0.0
    return {"emotion": emotion, "score": score_val}


# =============================================================
#                   LSTM SEQUENCE PREPROCESSOR
# =============================================================
import numpy as np
from flask import request, jsonify

# ===============================
#   PREPROCESS FUNCTION
# ===============================


def preprocess_sequence(sequence_input, expected_len=SEQ_LENGTH, n_features=n_features):
    """
    Convert input sequence to proper LSTM shape: (1, timesteps, features)
    Handles string or list input, pads/trims, scales features.
    """
    # Convert string/list → np.array
    if isinstance(sequence_input, str):
        seq = np.array([float(x.strip()) for x in sequence_input.split(",")])
    elif isinstance(sequence_input, list):
        seq = np.array(sequence_input, dtype=float)
    else:
        raise ValueError("Sequence must be list or comma-separated string.")

    # Flatten for comparison
    total_len = expected_len * n_features

    # Pad or trim

    if len(seq) < total_len:
        seq = np.pad(seq, (0, total_len - len(seq)), mode='constant')
    elif len(seq) > total_len:
        seq = seq[:total_len]

    # Reshape (1, timesteps, features)
    seq = seq.reshape(1, expected_len, n_features)

    # Scale (reshape to 2D, transform, reshape back)
    try:
        seq = scaler.transform(seq.reshape(-1, n_features)).reshape(1, expected_len, n_features)
    except Exception as e:
        raise ValueError(f"Error in scaling sequence: {e}")

    return seq


print("*********************")
print(FEATURE_NAMES)  # Devrait avoir 11 éléments
print("n_features",n_features)     # Devrait être 11
print("SEQ_LENGTH",SEQ_LENGTH)
print("*********************")

@app.route("/predict_stress", methods=["POST"])
def predict_stress_route():
    try:
        # Récupération des données JSON ou form
        if request.is_json:
            data = request.get_json()
        else:
            data = request.form.to_dict()

        if not data or "sequence" not in data:
            return jsonify({"error": "Missing 'sequence'"}), 400

        # Convertir la sequence en np.array
        seq_input = data["sequence"]
        if isinstance(seq_input, str):
            seq = np.array([float(x.strip()) for x in seq_input.split(",")])
        elif isinstance(seq_input, list):
            seq = np.array(seq_input, dtype=float)
        else:
            return jsonify({"error": "Sequence must be a list or string"}), 400

        # Vérifier le nombre de features attendus par le scaler
        n_features = scaler.n_features_in_
        total_len = SEQ_LENGTH * n_features

        # Pad ou trim pour correspondre à la forme attendue
        if len(seq) < total_len:
            seq = np.pad(seq, (0, total_len - len(seq)), mode='constant')
        elif len(seq) > total_len:
            seq = seq[:total_len]

        # Reshape pour LSTM
        seq = seq.reshape(1, SEQ_LENGTH, n_features)

        # Scaling
        seq_scaled = scaler.transform(seq.reshape(-1, n_features)).reshape(1, SEQ_LENGTH, n_features)

        # Prediction
        preds = lstm_model.predict(seq_scaled)
        idx = int(np.argmax(preds[0]))
        label = label_encoder.inverse_transform([idx])[0]

        return jsonify({
            "predicted_stress": label,
            "class_index": idx,
            "probabilities": preds[0].tolist()
        })

    except Exception as e:
        # Capture toute erreur et renvoie un message clair
        return jsonify({"error": str(e)}), 500


# =============================================================
#                USER STATE CLASSIFICATION LOGIC
# =============================================================

def classify_user_state(stress, emotion, posture):
    """
    Regles logiques simples pour définir :
    - distrait
    - focus
    - fatigue
    """
    if stress in ["high", "very high"] or emotion in ["angry", "sad"] or posture in ["C", "D"]:
        return "distrait"
    elif stress in ["low"] and emotion in ["happy", "neutral"] and posture in ["A", "B"]:
        return "focus"
    else:
        return "fatigue"


def generate_recommendations(user_state):
    """
    Recommandations intelligentes adaptées à l'état utilisateur.
    """
    recs = []

    if user_state == "distrait":
        recs.append("Prenez une pause de 5 minutes")
        recs.append("Faites quelques étirements")
        recs.append("Respirez profondément pendant 30 secondes")

    elif user_state == "fatigue":
        recs.append("Musique relaxante")
        recs.append("Baissez la luminosité de l'écran")
        recs.append("Buvez un verre d'eau")

    elif user_state == "focus":
        recs.append("Continuez votre travail")
        recs.append("Musique motivante")
        recs.append("Vous êtes productif !")

    return recs


# ----------------------
# POSTURE PREDICTION
# ----------------------

"""@app.route("/predict_posture", methods=["GET","POST"])
def predict_posture_route():
    try:
        data = request.get_json()
        if not data:
            return jsonify({"error": "No input"}), 400

        sex = 1 if data.get("SEX", "M") == "M" else 0
        activity_map = {"Low": 0, "Moderate": 1, "High": 2}
        activity = activity_map.get(data.get("ACTIVITY_LEVEL", "Moderate"), 1)

        features = np.array([[
            data.get("AGE", 0),
            data.get("WEIGHT", 0),
            data.get("HEIGHT", 0),
            sex,
            data.get("E", 0),
            data.get("I", 0),
            activity
        ]])

        scaled = posture_scaler.transform(features)
        pred = posture_model.predict(scaled)[0]

        posture_map = {0: "A", 1: "B", 2: "C", 3: "D"}

        return jsonify({"predicted_posture": posture_map.get(pred, "Unknown")})

    except Exception as e:
        return jsonify({"error": str(e)}), 500"""



@app.route("/predict_posture", methods=["POST"])
def predict_posture_route():
    try:
        # Récupération des données JSON envoyées par Postman
        if request.is_json:
            data = request.get_json()
        else:
            data = request.form.to_dict()

        if not data:
            return jsonify({"error": "No input received"}), 400

        # Conversion et mapping des features
        sex = 1 if data.get("SEX", "M") == "M" else 0
        activity_map = {"Low": 0, "Moderate": 1, "High": 2}
        activity = activity_map.get(data.get("ACTIVITY_LEVEL", "Moderate"), 1)

        # Construction du tableau des features attendu par le scaler posture
        features = np.array([[
            float(data.get("AGE", 0)),
            float(data.get("WEIGHT", 0)),
            float(data.get("HEIGHT", 0)),
            sex,
            float(data.get("E", 0)),
            float(data.get("I", 0)),
            activity
        ]])

        # Normalisation et prédiction
        scaled = posture_scaler.transform(features)
        pred = int(posture_model.predict(scaled)[0])

        # Mapping du label de sortie
        posture_map = {0: "A", 1: "B", 2: "C", 3: "D"}
        return jsonify({"predicted_posture": posture_map.get(pred, "Unknown")})

    except Exception as e:
        return jsonify({"error": str(e)}), 500


# ----------------------
# FULL SMART PREDICTION
# ----------------------
"""@app.route("/predict_all", methods=["POST","GET"])
def predict_all_route():
    try:
        data = request.get_json()
        res = {}

        # --- Stress ---
        if "sequence" in data:
            X = preprocess_sequence(data["sequence"])
            preds = lstm_model.predict(X)
            idx = int(np.argmax(preds[0]))
            label = label_encoder.inverse_transform([idx])[0]

            res["stress"] = {
                "predicted_stress": label,
                "probabilities": preds[0].tolist()
            }

        # --- Posture ---
        if "posture_data" in data:
            p = data["posture_data"]
            sex = 1 if p.get("SEX", "M") == "M" else 0
            activity_map = {"Low": 0, "Moderate": 1, "High": 2}
            activity = activity_map.get(p.get("ACTIVITY_LEVEL", "Moderate"), 1)

            features = np.array([[
                p.get("AGE", 0),
                p.get("WEIGHT", 0),
                p.get("HEIGHT", 0),
                sex,
                p.get("E", 0),
                p.get("I", 0),
                activity
            ]])

            scaled = posture_scaler.transform(features)
            pred = posture_model.predict(scaled)[0]

            posture_map = {0: "A", 1: "B", 2: "C", 3: "D"}
            res["posture"] = {"predicted_posture": posture_map.get(pred, "Unknown")}

        # --- Emotion ---
        res["emotion"] = predict_emotion()

        # --- User State Logic ---
        stress_label = res.get("stress", {}).get("predicted_stress", "low")
        emotion_label = res["emotion"].get("emotion", "neutral")
        posture_label = res.get("posture", {}).get("predicted_posture", "A")

        user_state = classify_user_state(stress_label, emotion_label, posture_label)
        res["user_state"] = user_state
        res["recommendations"] = generate_recommendations(user_state)

        return jsonify(res)

    except Exception as e:
        return jsonify({"error": str(e)}), 500
"""



@app.route("/predict_all", methods=["POST","GET"])
def predict_all_route():
    try:
        # Récupérer les données JSON ou GET
        data = request.get_json() if request.is_json else request.args.to_dict()
        if not data:
            return jsonify({"error":"No input received"}), 400

        res = {}

        # --------------------------
        # --- Stress Prediction ---
        # --------------------------
        if "sequence" in data:
            try:
                X = preprocess_sequence(data["sequence"])
                preds = lstm_model.predict(X)
                idx = int(np.argmax(preds[0]))
                label = label_encoder.inverse_transform([idx])[0]

                res["stress"] = {
                    "predicted_stress": label,
                    "class_index": idx,
                    "probabilities": preds[0].tolist()
                }
            except Exception as e:
                res["stress"] = {"error": f"Stress prediction failed: {str(e)}"}

        # --------------------------
        # --- Posture Prediction ---
        # --------------------------
        if "posture_data" in data:
            p = data["posture_data"]
            if isinstance(p, str): 
                p = json.loads(p)

            features_list = []
            sex = 1 if p.get("SEX","M")=="M" else 0
            activity_map = {"Low":0,"Moderate":1,"High":2}
            activity = activity_map.get(p.get("ACTIVITY_LEVEL","Moderate"),1)

            # Crée la liste de features dans le même ordre que FEATURE_NAMES
            for fname in FEATURE_NAMES:
                if fname.lower() == "sex":
                    features_list.append(sex)
                elif fname.lower() == "activity_level":
                    features_list.append(activity)
                else:
                    # Si la feature n’existe pas, on met 0 par défaut
                    features_list.append(float(p.get(fname, 0.0)))

            features = np.array([features_list])
            try:
                scaled = posture_scaler.transform(features)
                pred = int(posture_model.predict(scaled)[0])
                posture_map = {0:"A",1:"B",2:"C",3:"D"}
                res["posture"] = {"predicted_posture": posture_map.get(pred,"Unknown")}
            except Exception as e:
                res["posture"] = {"error": f"Posture prediction failed: {str(e)}"}

        # --------------------------
        # --- Emotion Prediction ---
        # --------------------------
        try:
            res["emotion"] = predict_emotion()
        except Exception as e:
            res["emotion"] = {"error": f"Emotion prediction failed: {str(e)}"}

        # --------------------------
        # --- User State & Recommendations ---
        # --------------------------
        stress_label = res.get("stress", {}).get("predicted_stress", "low")
        emotion_label = res.get("emotion", {}).get("emotion", "neutral")
        posture_label = res.get("posture", {}).get("predicted_posture", "A")

        user_state = classify_user_state(stress_label, emotion_label, posture_label)
        res["user_state"] = user_state
        res["recommendations"] = generate_recommendations(user_state)

        return jsonify(res)

    except Exception as e:
        return jsonify({"error": str(e)}), 500


# =============================================================
#                 ROUTE DASHBOARD / CAMERA
# =============================================================

# Page pour afficher la caméra
@app.route("/camera", methods=["POST","GET"])
def camera_page():
    return render_template_string("""
        <!DOCTYPE html>
        <html>
        <head>
            <title>SmartDesk Camera</title>
        </head>
        <body>
            <h1>SmartDesk Camera</h1>
            <img src="{{ url_for('video_feed') }}" width="640" height="480">
        </body>
        </html>
    """)

# Générateur de flux vidéo amélioré
def gen_frames():
    while True:
        success, frame = camera.read()
        if not success:
            break
        else:
            # Détecter l'émotion sur le frame
            emotion_data = detector.top_emotion(frame)

            # Ajouter du texte avec l'émotion détectée
            if emotion_data:
                emotion, score = emotion_data
                # Ensure score is a float (guard against None)
                try:
                    score_val = 0.0 if score is None else float(score)
                except Exception:
                    score_val = 0.0
                cv2.putText(frame, f"Emotion: {emotion} ({score_val:.2f})", 
                           (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
            
            # Ajouter timestamp
            from datetime import datetime
            timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            cv2.putText(frame, timestamp, (10, 60), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
            
            # Encode en JPEG
            ret, buffer = cv2.imencode('.jpg', frame)
            frame_bytes = buffer.tobytes()
            # Envoie au navigateur
            yield (b'--frame\r\n'
                   b'Content-Type: image/jpeg\r\n\r\n' + frame_bytes + b'\r\n')

# Endpoint vidéo pour le navigateur
@app.route('/video_feed')
def video_feed():
    return Response(gen_frames(), mimetype='multipart/x-mixed-replace; boundary=frame')




api_version="2024-12-01-preview"
endpoint="https://mahmo-mhq5hs0w-eastus2.cognitiveservices.azure.com/"
key="1Xba8bf1wMkMLEYbypo0BjnNlIQHh1sidAOPcADafKfpCtT50pJ8JQQJ99BKACHYHv6XJ3w3AAAAACOGYZKS" 




# =============================================================
#                AZURE OPENAI CHATBOT INTEGRATION
# =============================================================
from openai import AzureOpenAI
from flask import session

# Azure OpenAI configuration
AZURE_API_VERSION = "2024-12-01-preview"
AZURE_ENDPOINT = "https://mahmo-mhq5hs0w-eastus2.cognitiveservices.azure.com/"
AZURE_KEY = "YOUR_KEY_HERE"   # place your key here securely

client = AzureOpenAI(
    api_version=AZURE_API_VERSION,
    azure_endpoint=AZURE_ENDPOINT,
    api_key=AZURE_KEY,
)

deployment_name = "gpt-4.1-nano"

CHAT_PROMPT = """
You are TitanAcademy bot, a programming-only AI assistant.
Always respond in French.

Forbidden topics:
- politics, religion, psychology, medicine, social issues, news, etc.

If user asks outside programming:
"Out of domain. I only handle programming-related topics."
"""

@app.route("/chatbot", methods=["GET", "POST"])
def chatbot():
    if "messages" not in session:
        session["messages"] = [{"role": "system", "content": CHAT_PROMPT}]

    # Handle AJAX POST
    if request.method == "POST":
        data = request.get_json() or request.form
        user_msg = data.get("user_input", "").strip()
        if user_msg:
            session["messages"].append({"role": "user", "content": user_msg})

            response = client.chat.completions.create(
                model=deployment_name,
                messages=session["messages"],
                max_completion_tokens=300,
                temperature=0.8
            )

            bot_reply = response.choices[0].message.content
            session["messages"].append({"role": "assistant", "content": bot_reply})
            session.modified = True

            return jsonify({"messages": session["messages"]})

    # GET method returns full HTML page
    return render_template("chatbot.html", messages=session["messages"])





# =============================================================
#                    RUN SMARTDESK API
# =============================================================
if __name__ == "__main__":
    print("=" * 60)
    print("🚀 SmartDesk Dashboard Starting...")
    print("=" * 60)
    print(f"📊 Dashboard: http://localhost:5000")
    print(f"📷 Camera Feed: http://localhost:5000/camera")
    print(f"🎯 Emotion API: http://localhost:5000/predict_emotion")
    print(f"⚡ Stress API: POST http://localhost:5000/predict_stress")
    print(f"🧘 Posture API: POST http://localhost:5000/predict_posture")
    print(f"🔍 Full Analysis: POST http://localhost:5000/predict_all")
    print("=" * 60)
    
    app.run(debug=True, host="0.0.0.0", port=5000)