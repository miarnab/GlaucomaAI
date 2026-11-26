from pathlib import Path
import sys

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import streamlit as st
import torch
from PIL import Image
from torchvision import transforms
from models.resnet import get_model


MODEL_PATH = ROOT_DIR / "model.pth"

model = get_model()
if not MODEL_PATH.exists():
    st.error(f"Model weights not found: {MODEL_PATH}")
    st.stop()

model.load_state_dict(torch.load(MODEL_PATH, map_location="cpu"))
model.eval()

transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.5], [0.5])
])

st.title("Glaucoma Detection AI")

uploaded_file = st.file_uploader("Upload Fundus Image", type=["jpg", "png"])

if uploaded_file:
    image = Image.open(uploaded_file).convert("RGB")
    st.image(image, caption="Uploaded Image", use_column_width=True)

    img_tensor = transform(image).unsqueeze(0)

    with torch.no_grad():
        output = model(img_tensor)
        _, pred = torch.max(output, 1)

    classes = ['glaucoma', 'normal']  # MUST match training order
    result = classes[pred.item()]
    
    st.write(f"Prediction: {result}")
