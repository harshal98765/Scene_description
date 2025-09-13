# app.py (Hugging Face / Gradio-ready)
import os
import tempfile
import numpy as np
from PIL import Image
import torch
import gradio as gr
from transformers import BlipProcessor, BlipForConditionalGeneration
from ultralytics import YOLO
from gtts import gTTS

# -------- CONFIG ----------
# Use base for faster cold start; change to "-large" if you set GPU in Space
MODEL_NAME = "Salesforce/blip-image-captioning-base"
CONF_THRESHOLD = 0.35
USE_GPU = torch.cuda.is_available()

# -------- LOAD MODELS -----
print("Loading BLIP model:", MODEL_NAME)
processor = BlipProcessor.from_pretrained(MODEL_NAME)
blip_model = BlipForConditionalGeneration.from_pretrained(MODEL_NAME)
if USE_GPU:
    blip_model.to("cuda")

print("Loading YOLOv8n (will download weights if needed)...")
yolo = YOLO("yolov8n.pt")
if USE_GPU:
    yolo.to("cuda")

# -------- MAIN FUNCTION ---
def describe_scene(image):
    # gradio sends PIL Image when inputs=gr.Image(type="pil")
    if isinstance(image, str):
        pil = Image.open(image).convert("RGB")
    else:
        pil = image.convert("RGB") if isinstance(image, Image.Image) else Image.fromarray(image)

    # BLIP caption
    inputs = processor(pil, return_tensors="pt").to("cuda" if USE_GPU else "cpu")
    out = blip_model.generate(**inputs, max_new_tokens=50)
    caption = processor.decode(out[0], skip_special_tokens=True)

    # YOLO object detection
    frame = np.array(pil)[:, :, ::-1]  # RGB -> BGR
    results = yolo(frame, verbose=False)
    detected = []
    for r in results:
        for box in r.boxes:
            if float(box.conf) >= CONF_THRESHOLD:
                label = r.names[int(box.cls)]
                detected.append(label)
    if detected:
        caption += ". Objects detected: " + ", ".join(sorted(set(detected)))

    # Generate TTS (gTTS works in Spaces)
    tts = gTTS(text=caption, lang="en")
    tmp = tempfile.NamedTemporaryFile(suffix=".mp3", delete=False)
    tmp.close()
    tts.save(tmp.name)

    return caption, tmp.name

# -------- GRADIO UI -------
demo = gr.Interface(
    fn=describe_scene,
    inputs=gr.Image(type="pil", label="Upload Image"),
    outputs=[gr.Textbox(label="Scene Description"), gr.Audio(type="filepath", label="Audio")],
    title="Scene Description for Blind People",
    description="Upload an image and get a scene description with audio."
)

if __name__ == "__main__":
    demo.launch()
