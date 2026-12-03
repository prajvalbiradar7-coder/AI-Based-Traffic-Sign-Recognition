import tensorflow as tf
import numpy as np
import cv2
from PIL import Image

IMG_SIZE = 32

def load_model():
    model = tf.keras.models.load_model("traffic_sign_model.h5")
    return model

def predict_sign(image, model):
    image = cv2.resize(image, (IMG_SIZE, IMG_SIZE))
    image = image / 255.0
    image = np.expand_dims(image, axis=0)

    prediction = model.predict(image)
    class_id = np.argmax(prediction)

    return class_id