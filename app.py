import av
import streamlit as st
import numpy as np
import cv2
import json
import os
import time
from PIL import Image
from pathlib import Path
from tensorflow.keras.models import load_model
from streamlit_webrtc import webrtc_streamer, VideoProcessorBase, RTCConfiguration

# --------------------------------------------------
# PAGE CONFIGURATION
# --------------------------------------------------

st.set_page_config(
    page_title="AI Traffic Sign Recognition",
    page_icon="🚦",
    layout="wide"
)

st.title("🚦 AI-Based Traffic Sign Recognition")
st.write(
    "Recognize traffic signs using Artificial Intelligence "
    "through your camera or an uploaded image."
)

MODEL_PATH = "traffic_sign_model.h5"

# --------------------------------------------------
# TRAFFIC SIGN INFORMATION
# --------------------------------------------------

SIGN_INFO = {
    "stop": {
        "meaning": "This sign indicates that vehicles must come to a complete stop.",
        "action": "Bring your vehicle to a complete stop. Check traffic from both directions. Proceed only when safe.",
        "purpose": "Controls traffic at intersections and helps prevent collisions.",
        "where": "Road intersections, busy junctions and areas with crossing traffic.",
        "safety": "Ignoring this sign can cause serious accidents and endanger pedestrians."
    },
    "speed": {
        "meaning": "This sign indicates a maximum or minimum permitted speed.",
        "action": "Follow the speed limit displayed on the sign.",
        "purpose": "Helps maintain safe traffic speed.",
        "where": "Highways, residential roads and other regulated roads.",
        "safety": "Exceeding speed limits increases the risk of accidents."
    },
    "yield": {
        "meaning": "Give way to traffic on the priority road.",
        "action": "Slow down and allow other traffic to pass when necessary.",
        "purpose": "Controls priority at road junctions.",
        "where": "Intersections and merging roads.",
        "safety": "Failure to yield can cause collisions."
    }
}

# --------------------------------------------------
# LOAD MODEL
# --------------------------------------------------

@st.cache_resource
def get_model():
    if not os.path.exists(MODEL_PATH):
        return None

    return load_model(MODEL_PATH, compile=False)


# --------------------------------------------------
# LOAD CLASS NAMES
# --------------------------------------------------

def get_class_names(number_of_classes):

    # First preference: class_names.json
    json_path = Path("class_names.json")

    if json_path.exists():
        with open(json_path, "r", encoding="utf-8") as file:
            data = json.load(file)

        if isinstance(data, dict):
            try:
                names = [
                    str(data[str(i)])
                    for i in range(number_of_classes)
                ]
            except KeyError:
                names = None
        elif isinstance(data, list):
            names = [str(item) for item in data]
        else:
            names = None

        if names and len(names) == number_of_classes:
            return names

    # Second preference: training dataset folders
    possible_folders = [
        Path("dataset/Train"),
        Path("dataset/train"),
        Path("Train"),
        Path("train"),
        Path("data/Train"),
        Path("data/train")
    ]

    for folder in possible_folders:
        if folder.exists() and folder.is_dir():

            folders = [
                item.name
                for item in folder.iterdir()
                if item.is_dir()
            ]

            try:
                folders.sort(key=lambda x: int(x))
            except ValueError:
                folders.sort()

            if len(folders) == number_of_classes:
                return folders

    # Safe fallback
    return [
        f"Class {i}"
        for i in range(number_of_classes)
    ]


# --------------------------------------------------
# IMAGE PREPROCESSING
# --------------------------------------------------

def preprocess_image(image, model):

    input_shape = model.input_shape

    if isinstance(input_shape, list):
        input_shape = input_shape[0]

    height = input_shape[1] or 64
    width = input_shape[2] or 64
    channels = input_shape[3] if len(input_shape) > 3 else 3

    if channels == 1:
        image = image.convert("L")
    else:
        image = image.convert("RGB")

    image = image.resize((width, height))

    image_array = np.array(image, dtype=np.float32)

    if channels == 1:
        image_array = np.expand_dims(image_array, axis=-1)

    image_array = image_array / 255.0

    image_array = np.expand_dims(image_array, axis=0)

    return image_array


# --------------------------------------------------
# AI PREDICTION
# --------------------------------------------------

def predict_sign(image, model, class_names):

    processed_image = preprocess_image(image, model)

    predictions = model.predict(
        processed_image,
        verbose=0
    )

    scores = np.asarray(predictions).reshape(-1)

    predicted_index = int(np.argmax(scores))

    confidence = float(scores[predicted_index]) * 100

    if predicted_index < len(class_names):
        sign_name = class_names[predicted_index]
    else:
        sign_name = f"Class {predicted_index}"

    return sign_name, confidence


# --------------------------------------------------
# DISPLAY SIGN INFORMATION
# --------------------------------------------------

def display_sign_information(name, confidence):

    normalized_name = name.lower()

    if "stop" in normalized_name:
        info = SIGN_INFO["stop"]

    elif "speed" in normalized_name:
        info = SIGN_INFO["speed"]

    elif "yield" in normalized_name or "give way" in normalized_name:
        info = SIGN_INFO["yield"]

    else:
        info = {
            "meaning": f"The AI model recognized this sign as {name}.",
            "action": "Follow the instructions displayed on the actual road sign.",
            "purpose": "Provides traffic guidance and helps regulate road use.",
            "where": "Roads, intersections and traffic-controlled areas.",
            "safety": "Always verify road signs and follow official traffic regulations."
        }

    st.subheader("Detailed Sign Explanation")

    st.markdown(f"""
### 🚦 {name}

**Meaning**

{info["meaning"]}

**Driver Action**

{info["action"]}

**Purpose**

{info["purpose"]}

**Where is it used?**

{info["where"]}

**Safety Importance**

{info["safety"]}
""")

    st.metric("AI Recognition Confidence", f"{confidence:.2f}%")

    if confidence < 60:
        st.warning("Low confidence. Please capture a clearer image.")

    st.caption(
        "AI predictions are for demonstration purposes. "
        "Always follow official road signs and traffic regulations."
    )


# --------------------------------------------------
# LOAD MODEL AND CLASS INFORMATION
# --------------------------------------------------

try:
    model = get_model()

    if model is None:
        st.error(
            "Model file not found! Place traffic_sign_model.h5 "
            "in the same folder as app.py."
        )
        st.stop()

    number_of_classes = int(model.output_shape[-1])
    class_names = get_class_names(number_of_classes)
    
if len(class_names) != number_of_classes:
    st.error(
        f"Class mismatch! Model expects {number_of_classes} "
        f"classes, but found {len(class_names)}."
    )
    st.stop()
except Exception as error:
    st.error(f"Unable to load AI model: {error}")
    st.stop()


# --------------------------------------------------
# MAIN INTERFACE
# --------------------------------------------------

st.divider()

camera_tab, upload_tab = st.tabs([
    "📷 Live Camera Recognition",
    "🖼️ Upload Traffic Sign"
])


# --------------------------------------------------
# CAMERA PROCESSOR
# --------------------------------------------------

class TrafficSignVideoProcessor(VideoProcessorBase):

    def __init__(self):
        self.model = get_model()
        self.class_names = get_class_names(
            int(self.model.output_shape[-1])
        )
        self.last_prediction = "Waiting for sign..."
        self.last_confidence = 0.0
        self.frame_count = 0
        self.last_time = 0

    def recv(self, frame):

        img = frame.to_ndarray(format="bgr24")

        self.frame_count += 1

        # Predict approximately twice per second
        if time.time() - self.last_time >= 0.5:

            try:
                rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
                pil_image = Image.fromarray(rgb)

                name, confidence = predict_sign(
                    pil_image,
                    self.model,
                    self.class_names
                )

                self.last_prediction = name
                self.last_confidence = confidence
                self.last_time = time.time()

            except Exception:
                self.last_prediction = "Recognition error"

        # Draw prediction on camera screen
        cv2.rectangle(
            img,
            (10, 10),
            (img.shape[1] - 10, 85),
            (0, 0, 0),
            -1
        )

        cv2.putText(
            img,
            f"Sign: {self.last_prediction}",
            (20, 40),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (0, 255, 0),
            2
        )

        cv2.putText(
            img,
            f"Confidence: {self.last_confidence:.2f}%",
            (20, 70),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (255, 255, 255),
            2
        )

        return av.VideoFrame.from_ndarray(
    img,
    format="bgr24"
)


# --------------------------------------------------
# LIVE CAMERA TAB
# --------------------------------------------------

with camera_tab:

    st.subheader("Live Traffic Sign Detection")

    st.write(
        "Click Open Camera to give permission and start "
        "live traffic sign recognition."
    )

    if "camera_active" not in st.session_state:
        st.session_state.camera_active = False

    if not st.session_state.camera_active:

        if st.button(
            "📷 Open Camera",
            type="primary",
            use_container_width=True
        ):
            st.session_state.camera_active = True
            st.rerun()

    else:

        if st.button(
            "⏹ Stop Camera",
            type="secondary",
            use_container_width=True
        ):
            st.session_state.camera_active = False
            st.rerun()

        st.info(
            "Camera is active. Point it towards a traffic sign."
        )

        webrtc_ctx = webrtc_streamer(
            key="traffic-sign-camera",
            video_processor_factory=TrafficSignVideoProcessor,
            rtc_configuration=RTCConfiguration({
                "iceServers": [
                    {"urls": ["stun:stun.l.google.com:19302"]}
                ]
            }),
            media_stream_constraints={
                "video": True,
                "audio": False
            },
            async_processing=True
        )

        st.caption(
            "Allow camera access in your browser when prompted. "
            "Use Stop Camera to end live recognition."
        )


# --------------------------------------------------
# UPLOAD IMAGE TAB
# --------------------------------------------------

with upload_tab:

    st.subheader("Upload a Traffic Sign Image")

    uploaded_file = st.file_uploader(
        "Choose a traffic sign image",
        type=["jpg", "jpeg", "png"]
    )

    if uploaded_file is not None:

        try:
            image = Image.open(uploaded_file).convert("RGB")

            st.image(
                image,
                caption="Uploaded Traffic Sign",
                use_container_width=True
            )

            if st.button(
                "🔍 Recognize Traffic Sign",
                type="primary"
            ):

                with st.spinner("AI is analyzing the traffic sign..."):

                    name, confidence = predict_sign(
                        image,
                        model,
                        class_names
                    )

                st.success(f"Detected Sign: {name}")

                display_sign_information(
                    name,
                    confidence
                )

        except Exception as error:
            st.error(f"Unable to process image: {error}")


# --------------------------------------------------
# FOOTER
# --------------------------------------------------

st.divider()

st.caption(
    "AI-Based Traffic Sign Recognition System | "
    "Powered by TensorFlow, OpenCV and Streamlit"
)
