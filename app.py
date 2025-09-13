
import cv2
import time
import torch
from PIL import Image
from ultralytics import YOLO
from transformers import BlipProcessor, BlipForConditionalGeneration
import pyttsx3

# -----------------------------
# SETTINGS
# -----------------------------
FRAME_INTERVAL_SEC = 4    # delay between frames so TTS can finish
CONF_THRESHOLD = 0.35     # YOLO min confidence
USE_GPU = torch.cuda.is_available()

# -----------------------------
# LOAD MODELS
# -----------------------------
print("Loading BLIP-Large model...")
processor = BlipProcessor.from_pretrained("Salesforce/blip-image-captioning-large")
blip_model = BlipForConditionalGeneration.from_pretrained("Salesforce/blip-image-captioning-large")
if USE_GPU:
    blip_model.to("cuda")

print("Loading YOLOv8n...")
yolo = YOLO("yolov8n.pt")
if USE_GPU:
    yolo.to("cuda")

# -----------------------------
# TTS FUNCTION (re-initialize every time)
# -----------------------------
def speak(text):
    engine = pyttsx3.init(driverName="sapi5")  # Windows
    engine.setProperty("rate", 150)  # slower for clarity
    voices = engine.getProperty("voices")
    engine.setProperty("voice", voices[0].id)  # change to [1] for female voice
    engine.say(text)
    engine.runAndWait()
    engine.stop()

# -----------------------------
# SCENE DESCRIPTION
# -----------------------------
def describe_scene(frame):
    # BLIP caption
    pil_image = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    inputs = processor(pil_image, return_tensors="pt").to("cuda" if USE_GPU else "cpu")
    out = blip_model.generate(**inputs, max_new_tokens=50)
    caption = processor.decode(out[0], skip_special_tokens=True)

    # YOLO objects
    results = yolo(frame, verbose=False)
    detected = []
    for r in results:
        for box in r.boxes:
            if float(box.conf) >= CONF_THRESHOLD:
                label = r.names[int(box.cls)]
                detected.append(label)
    if detected:
        caption += ". Objects detected: " + ", ".join(set(detected))

    return caption

# -----------------------------
# MAIN LOOP
# -----------------------------
def main():
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("Error: Camera not accessible")
        return

    print("Press 'q' to quit.")

    while True:
        ret, frame = cap.read()
        if not ret:
            print("Failed to capture frame.")
            break

        description = describe_scene(frame)
        print("Scene:", description)

        # Speak each description separately
        speak(description)

        # Wait before next frame (so speech finishes)
        time.sleep(FRAME_INTERVAL_SEC)

        cv2.imshow("Camera Feed", frame)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()


