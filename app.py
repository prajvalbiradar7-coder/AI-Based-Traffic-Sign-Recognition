import av
import json
import os
import time
import threading
from pathlib import Path

import cv2
import numpy as np
import streamlit as st
from PIL import Image
from tensorflow.keras.models import load_model
from streamlit_webrtc import webrtc_streamer, VideoProcessorBase, RTCConfiguration

# =========================================================
# PAGE CONFIG
# =========================================================
st.set_page_config(
    page_title="AI Traffic Sign Recognition",
    page_icon="🚦",
    layout="wide"
)

MODEL_PATH = Path("traffic_sign_model.h5")
CLASS_NAMES_PATH = Path("class_names.json")

st.title("🚦 AI-Based Traffic Sign Recognition")
st.write(
    "Recognize traffic signs using a trained TensorFlow model. "
    "Upload an image or choose to start the camera."
)

# =========================================================
# SIGN INFORMATION
# GTSRB class IDs 0-42. This information is used only after
# the model class index has been mapped to the correct label.
# =========================================================
GTSRB_NAMES = [
    "Speed limit (20 km/h)", "Speed limit (30 km/h)",
    "Speed limit (50 km/h)", "Speed limit (60 km/h)",
    "Speed limit (70 km/h)", "Speed limit (80 km/h)",
    "End of speed limit (80 km/h)", "Speed limit (100 km/h)",
    "Speed limit (120 km/h)", "No passing",
    "No passing for vehicles over 3.5 tonnes",
    "Right-of-way at the next intersection", "Priority road",
    "Yield", "Stop", "No vehicles",
    "Vehicles over 3.5 tonnes prohibited", "No entry",
    "General caution", "Dangerous curve to the left",
    "Dangerous curve to the right", "Double curve",
    "Bumpy road", "Slippery road", "Road narrows on the right",
    "Road work", "Traffic signals", "Pedestrians",
    "Children crossing", "Bicycles crossing",
    "Beware of ice/snow", "Wild animals crossing",
    "End of all speed and passing limits", "Turn right ahead",
    "Turn left ahead", "Ahead only", "Go straight or right",
    "Go straight or left", "Keep right", "Keep left",
    "Roundabout mandatory", "End of no passing",
    "End of no passing by vehicles over 3.5 tonnes"
]

def describe_sign(name):
    n = name.lower()

    if "speed limit" in n and "end" not in n:
        digits = "".join(ch for ch in name if ch.isdigit())
        limit = f"{digits} km/h" if digits else "the displayed speed"
        return {
            "meaning": f"This sign sets a maximum speed of {limit}.",
            "action": "Keep your speed at or below the displayed limit, while adapting to road and weather conditions.",
            "purpose": "Regulates vehicle speed to reduce risk and improve traffic flow.",
            "where": "Roads where a specific speed limit applies.",
            "safety": "Excessive speed reduces reaction time and increases crash severity."
        }

    if "stop" == n or n.startswith("stop "):
        return {
            "meaning": "Vehicles must come to a complete stop.",
            "action": "Stop before the stop line or intersection. Check for pedestrians and traffic, then proceed only when safe.",
            "purpose": "Assigns a clear stopping requirement at an intersection or crossing.",
            "where": "Intersections and other locations requiring a mandatory stop.",
            "safety": "Rolling through a stop sign can cause serious collisions."
        }

    if "yield" in n or "right-of-way" in n:
        return {
            "meaning": "Give way to traffic that has priority.",
            "action": "Slow down, be prepared to stop, and proceed only when you can do so safely.",
            "purpose": "Controls priority where traffic streams meet.",
            "where": "Intersections and merging roads.",
            "safety": "Failing to yield can cause side-impact collisions."
        }

    if "no entry" in n:
        return {
            "meaning": "Entry is prohibited from this direction.",
            "action": "Do not enter the road from this approach. Find a permitted route.",
            "purpose": "Prevents vehicles entering restricted or one-way roads in the wrong direction.",
            "where": "One-way road exits and restricted entrances.",
            "safety": "Entering against traffic can cause head-on collisions."
        }

    if "no passing" in n:
        return {
            "meaning": "Overtaking is prohibited for the vehicles covered by the sign.",
            "action": "Do not overtake until the restriction ends and passing is legal and safe.",
            "purpose": "Reduces dangerous overtaking manoeuvres.",
            "where": "Roads with limited visibility or hazardous passing conditions.",
            "safety": "Unsafe overtaking can cause severe head-on crashes."
        }

    if "priority road" in n:
        return {
            "meaning": "You are travelling on a priority road.",
            "action": "Continue cautiously and remain alert for other road users.",
            "purpose": "Indicates priority at upcoming intersections.",
            "where": "Roads with priority over intersecting minor roads.",
            "safety": "Having priority does not remove the need to drive carefully."
        }

    if "no vehicles" in n or "prohibited" in n:
        return {
            "meaning": "The specified vehicle type or all vehicles are prohibited.",
            "action": "Do not proceed if your vehicle is covered by the restriction.",
            "purpose": "Restricts traffic in areas where vehicle access is not allowed.",
            "where": "Restricted roads and controlled areas.",
            "safety": "Ignoring access restrictions can create dangerous conflicts."
        }

    if "keep right" in n or "keep left" in n:
        side = "right" if "right" in n else "left"
        return {
            "meaning": f"Pass the obstruction or traffic island on the {side}.",
            "action": f"Keep to the {side} as indicated by the sign.",
            "purpose": "Guides vehicles around islands and obstacles.",
            "where": "Traffic islands, divided roads and obstructions.",
            "safety": "Following the indicated side helps prevent head-on conflicts."
        }

    if "turn right" in n or "turn left" in n:
        side = "right" if "right" in n else "left"
        return {
            "meaning": f"You must turn {side} ahead.",
            "action": f"Prepare for the {side} turn, signal as required and check for pedestrians and other traffic.",
            "purpose": "Directs vehicles along the permitted route.",
            "where": "Intersections and directional approaches.",
            "safety": "Last-second turns can cause collisions."
        }

    if "ahead only" in n:
        return {
            "meaning": "Traffic must continue straight ahead.",
            "action": "Continue straight; do not turn at this point.",
            "purpose": "Restricts turning movements.",
            "where": "Controlled intersections and one-way approaches.",
            "safety": "Making a prohibited turn can conflict with other traffic."
        }

    if "roundabout" in n:
        return {
            "meaning": "A roundabout is ahead or must be followed.",
            "action": "Reduce speed and follow the roundabout's direction and local priority rules.",
            "purpose": "Organizes traffic around a circular intersection.",
            "where": "Roundabout intersections.",
            "safety": "Watch for vehicles already circulating and for pedestrians."
        }

    if any(word in n for word in [
        "curve", "double curve", "bumpy", "slippery", "narrows",
        "road work", "traffic signals", "pedestrians", "children",
        "bicycles", "ice", "snow", "wild animals", "caution"
    ]):
        return {
            "meaning": f"This warning sign alerts drivers to: {name}.",
            "action": "Reduce speed, stay alert and be prepared for the hazard.",
            "purpose": "Warns road users about a condition that may require extra care.",
            "where": "Road sections where the indicated hazard may be present.",
            "safety": "Ignoring warning signs can lead to loss of control or collisions."
        }

    if "end of" in n:
        return {
            "meaning": f"This sign indicates that the restriction named in '{name}' has ended.",
            "action": "Continue to obey all other posted signs and applicable speed limits.",
            "purpose": "Marks the end of a previous traffic restriction.",
            "where": "At the end of a regulated road section.",
            "safety": "The end of one restriction does not mean all restrictions have ended."
        }

    return {
        "meaning": f"The model label is {name}.",
        "action": "Read and follow the actual roadside sign and local traffic rules.",
        "purpose": "Provides information or instructions to road users.",
        "where": "As indicated by the roadside placement.",
        "safety": "Never rely on an uncertain AI prediction instead of the real sign."
    }

# =========================================================
# MODEL AND LABEL LOADING
# =========================================================
@st.cache_resource
def load_traffic_model():
    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Missing {MODEL_PATH.name}. Put it in the same GitHub folder as app.py."
        )
    return load_model(str(MODEL_PATH), compile=False)

def load_labels(model_class_count):
    """
    Preferred: class_names.json saved from train_ds.class_names
    during the exact training run.

    Fallback: standard GTSRB numeric folder IDs 0..42 in
    TensorFlow's alphabetical directory order. This fallback
    is valid only if training used folders named exactly 0..42.
    """
    if CLASS_NAMES_PATH.exists():
        with open(CLASS_NAMES_PATH, "r", encoding="utf-8") as f:
            labels = json.load(f)

        if isinstance(labels, dict):
            # Accept a dict with numeric keys; keys must cover 0..N-1.
            labels = [labels.get(str(i)) for i in range(model_class_count)]

        if not isinstance(labels, list) or len(labels) != model_class_count:
            raise ValueError(
                "class_names.json must contain exactly "
                f"{model_class_count} labels in model output order."
            )
        return [str(x) for x in labels]

    if model_class_count == 43:
        # image_dataset_from_directory sorts directory names
        # alphabetically. For folders named "0"..."42", this is
        # lexicographic order, not numeric order.
        folder_ids = sorted([str(i) for i in range(43)])
        return [GTSRB_NAMES[int(folder_id)] for folder_id in folder_ids]

    return [f"Class {i}" for i in range(model_class_count)]

try:
    model = load_traffic_model()
    output_shape = model.output_shape
    if isinstance(output_shape, list):
        output_shape = output_shape[0]
    NUM_CLASSES = int(output_shape[-1])
    CLASS_NAMES = load_labels(NUM_CLASSES)
except Exception as exc:
    st.error(f"Could not load the recognition model: {exc}")
    st.stop()

# =========================================================
# PREPROCESSING AND PREDICTION
# =========================================================
def preprocess_image(pil_image):
    input_shape = model.input_shape
    if isinstance(input_shape, list):
        input_shape = input_shape[0]

    if len(input_shape) != 4:
        raise ValueError(f"Unsupported model input shape: {input_shape}")

    height = int(input_shape[1] or 32)
    width = int(input_shape[2] or 32)
    channels = int(input_shape[3] or 3)

    if channels == 1:
        pil_image = pil_image.convert("L")
    else:
        pil_image = pil_image.convert("RGB")

    pil_image = pil_image.resize((width, height), Image.Resampling.BILINEAR)
    arr = np.asarray(pil_image, dtype=np.float32)

    if channels == 1:
        arr = np.expand_dims(arr, axis=-1)

    # ASSUMPTION: training images were normalized to [0, 1].
    # This matches the preprocessing in the supplied app.py.
    arr = arr / 255.0
    return np.expand_dims(arr, axis=0)

def predict_sign(pil_image):
    batch = preprocess_image(pil_image)
    raw = model.predict(batch, verbose=0)
    scores = np.asarray(raw).reshape(-1)

    if len(scores) != len(CLASS_NAMES):
        raise ValueError(
            f"Model returned {len(scores)} scores, but there are "
            f"{len(CLASS_NAMES)} class labels."
        )

    idx = int(np.argmax(scores))
    score = float(scores[idx])

    # Convert probabilities to a percentage. If the model outputs
    # logits rather than probabilities, softmax them for display.
    if np.any(scores < 0) or not np.isclose(np.sum(scores), 1.0, atol=0.05):
        shifted = scores - np.max(scores)
        exp_scores = np.exp(shifted)
        probs = exp_scores / np.sum(exp_scores)
        score = float(probs[idx])

    return CLASS_NAMES[idx], score * 100.0, idx

def show_result(pil_image, name, confidence, class_index):
    st.success(f"Recognized sign: {name}")
    st.caption(f"Model output index: {class_index}")
    info = describe_sign(name)

    st.subheader("Detailed Sign Explanation")
    st.markdown(f"### 🚦 {name}")
    st.markdown(f"**Meaning**\n\n{info['meaning']}")
    st.markdown(f"**Driver Action**\n\n{info['action']}")
    st.markdown(f"**Purpose**\n\n{info['purpose']}")
    st.markdown(f"**Where is it used?**\n\n{info['where']}")
    st.markdown(f"**Safety Importance**\n\n{info['safety']}")
    st.metric("AI Recognition Confidence", f"{confidence:.2f}%")

    if confidence < 60:
        st.warning("Low confidence. Try a clear, well-lit image with the sign filling more of the frame.")
    st.caption(
        "For educational demonstration only. Follow official road signs "
        "and local traffic regulations. AI recognition may be wrong."
    )

# =========================================================
# MAIN INTERFACE
# =========================================================
camera_tab, upload_tab = st.tabs(["📷 Live Camera", "🖼️ Upload Image"])

# =========================================================
# CAMERA PROCESSOR
# =========================================================
class TrafficSignVideoProcessor(VideoProcessorBase):
    def __init__(self):
        self.last_prediction = "Waiting for sign..."
        self.last_confidence = 0.0
        self.last_class_index = -1
        self.last_run = 0.0
        self.lock = threading.Lock()

    def recv(self, frame):
        bgr = frame.to_ndarray(format="bgr24")
        now = time.time()

        if now - self.last_run >= 0.7:
            try:
                rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                pil = Image.fromarray(rgb)
                name, confidence, idx = predict_sign(pil)
                with self.lock:
                    self.last_prediction = name
                    self.last_confidence = confidence
                    self.last_class_index = idx
                self.last_run = now
            except Exception as exc:
                with self.lock:
                    self.last_prediction = f"Recognition error: {str(exc)[:60]}"
                    self.last_confidence = 0.0
                    self.last_class_index = -1
                self.last_run = now

        with self.lock:
            label = self.last_prediction
            confidence = self.last_confidence

        cv2.rectangle(bgr, (8, 8), (min(bgr.shape[1] - 8, 900), 76), (0, 0, 0), -1)
        cv2.putText(
            bgr, f"Sign: {label[:65]}", (18, 35),
            cv2.FONT_HERSHEY_SIMPLEX, 0.62, (0, 255, 0), 2
        )
        cv2.putText(
            bgr, f"Confidence: {confidence:.1f}%", (18, 62),
            cv2.FONT_HERSHEY_SIMPLEX, 0.52, (255, 255, 255), 1
        )
        return av.VideoFrame.from_ndarray(bgr, format="bgr24")

with camera_tab:
    st.subheader("Live Traffic Sign Recognition")
    st.write("The camera starts only after you press Start Camera and grant browser permission.")

    webrtc_streamer(
        key="traffic-sign-recognition-camera",
        video_processor_factory=TrafficSignVideoProcessor,
        rtc_configuration=RTCConfiguration({
            "iceServers": [{"urls": ["stun:stun.l.google.com:19302"]}]
        }),
        media_stream_constraints={"video": True, "audio": False},
        async_processing=True,
    )

    st.info(
        "Use the Start button inside the camera panel to begin. "
        "Use Stop to turn the camera off."
    )

with upload_tab:
    st.subheader("Upload a Traffic Sign Image")
    uploaded = st.file_uploader(
        "Choose an image",
        type=["jpg", "jpeg", "png"]
    )

    if uploaded is not None:
        try:
            image = Image.open(uploaded).convert("RGB")
            st.image(image, caption="Uploaded traffic sign", use_container_width=True)

            if st.button("🔍 Recognize Traffic Sign", type="primary"):
                with st.spinner("Analyzing image..."):
                    name, confidence, idx = predict_sign(image)
                show_result(image, name, confidence, idx)
        except Exception as exc:
            st.error(f"Could not process this image: {exc}")

st.divider()
st.caption(
    "AI-Based Traffic Sign Recognition | TensorFlow · OpenCV · Streamlit"
)

