# Sign Language Translator (Mini Project)

This is a minor project that serves as the foundation for a future Real-Time Sign Language Translator.  
It uses MediaPipe and OpenCV to detect hand landmarks and classify them into English alphabet signs (A–Z), along with gestures for space and backspace to dynamically form complete sentences in real time.

---

## Project Overview

This system captures hand gestures using a webcam and converts them into corresponding English letters.  
By recognizing space and backspace gestures, it allows users to build and edit sentences naturally through sign language.

This project is designed as a base model — future versions will include:
- Real-time translation into spoken language  
- Firebase integration  
- AI-driven sentence formation  
- Web/video call support

---

## Folder Structure

```
SignLanguageTranslator/
│
├── data/                     # Contains images captured for each gesture
│
├── collect_imgs.py           # Captures gesture images from webcam
├── create_dataset.py         # Converts images into structured dataset (data.pickle)
├── train_classifier.py       # Trains ML model and saves as model.p
├── inference_classifier.py   # Runs real-time gesture recognition using webcam
│
├── data.pickle               # Serialized dataset (created after running create_dataset.py)
├── model.p                   # Trained model used for inference
│
├── requirements.txt          # Python dependencies
├── README.md                 # Project documentation
└── LICENSE                   # License file
```

---

## Tech Stack

- Python 3.8+
- OpenCV – real-time webcam image capture  
- MediaPipe – hand landmark detection  
- NumPy and Pandas – data processing  
- Scikit-learn – gesture classification (Random Forest / SVM)

---

## How to Run

### 1. Clone the Repository
```bash
git clone https://github.com/Sarthak-47/SignLanguageTranslator-Mini.git
cd SignLanguageTranslator-Mini
```

### 2. Install Dependencies
Make sure you have Python installed, then run:
```bash
pip install -r requirements.txt
```

### 3. (Optional) Collect Your Own Gesture Images
Run:
```bash
python collect_imgs.py
```
This script opens your webcam and lets you capture gesture images for each alphabet.  
They will be saved inside the `data/` directory, organized by label.

### 4. Create the Dataset
Convert the captured images into a dataset:
```bash
python create_dataset.py
```
This will generate a file named `data.pickle` that stores your processed image data.

### 5. Train the Classifier
Train your model on the dataset:
```bash
python train_classifier.py
```
A trained model will be saved as `model.p`.

### 6. Run Real-Time Gesture Recognition
Finally, launch the translator:
```bash
python inference_classifier.py
```
This will open a webcam window that recognizes hand gestures and displays the detected letters and the sentence being formed in real time.

---

## Example Workflow

1. Make sure your hand is visible to the webcam.  
2. Perform a sign corresponding to an alphabet (A–Z).  
3. The system will predict the letter and display it on-screen.  
4. Use the space sign to add spacing and backspace sign to delete.  
5. Watch the sentence build up live as you sign.

---

## Future Enhancements

- Integrate Firebase for user data and session storage  
- Use LLMs to auto-correct or generate grammatically correct sentences  
- Add text-to-speech (TTS) and speech-to-text (STT) support  
- Build a web-based UI for accessibility and integration into video calls  

---

## Author

Sarthak Singh  
B.Tech CSE (AI & ML), SRM Institute of Science and Technology  

---

## License

This project is licensed under the MIT License — see the [LICENSE](LICENSE) file for details.
