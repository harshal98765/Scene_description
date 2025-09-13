# Scene Description for Blind People 🎥🗣️

This project provides **real-time scene description for visually impaired people** using computer vision and text-to-speech.  
When the camera is turned on, the system captures the environment, generates a **scene description**, and reads it aloud with voice.

---

## 🚀 Features
- Real-time object and scene detection
- Descriptions generated using BLIP / HuggingFace models
- Text-to-speech support (gTTS / pyttsx3)
- Helps visually impaired people understand their surroundings

---

## 🛠️ Tech Stack
- **Python 3**
- **PyTorch** (for deep learning models)
- **Transformers (HuggingFace)** for scene description
- **OpenCV** for capturing video
- **gTTS / pyttsx3** for voice output

---

## 📂 Project Structure

scene-description-for-blind/
│── app.py # Main application
│── requirements.txt # Dependencies
│── README.md # Project documentation
│── .gitignore # Ignore unnecessary files
│── venv/ # Virtual environment (not pushed)



---

## ⚡ Installation
Clone the repository:
```bash
git clone https://github.com/your-username/scene-description-for-blind.git
cd scene-description-for-blind


Create a virtual environment: python -m venv venv

Activate the environment: On Windows: venv\Scripts\activate

On Mac/Linux: source venv/bin/activate

Install dependencies:

pip install -r requirements.txt

▶️ Run the Project
python app.py

🎯 Future Improvements

Improve scene description accuracy

Reduce camera lag

Add support for multiple languages

Build a mobile-friendly version

👨‍💻 Author

Developed by Harshal Shete ✨


---

## 🔹 Next Steps
Now run:
```powershell
git add .gitignore README.md
git commit -m "Added README and .gitignore"
git push