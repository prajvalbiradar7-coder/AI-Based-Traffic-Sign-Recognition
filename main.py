from model import load_model, predict_sign
from PIL import Image
import numpy as np

def recognize_traffic_sign(image):
    model = load_model()
    sign_id = predict_sign(image, model)
    return sign_id