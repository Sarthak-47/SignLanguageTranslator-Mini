import cv2
import mediapipe as mp
import numpy as np
import pickle
from collections import deque, Counter

# Initialize MediaPipe Hands
mp_hands = mp.solutions.hands
hands = mp_hands.Hands(static_image_mode=False, max_num_hands=1)
mp_draw = mp.solutions.drawing_utils

# Load the trained model
with open('model.p', 'rb') as f:
    model = pickle.load(f)['model']

# Buffer for smoothing predictions
buffer = deque(maxlen=20)
last_prediction = ''
prediction_counter = 0
CONFIRM_FRAMES = 15

sentence = ''

cap = cv2.VideoCapture(0)

# Define bounding box coordinates (shift right example)
BOX_TOP_LEFT = (200, 100)
BOX_BOTTOM_RIGHT = (500, 400)

def create_sentence_image(text, width=600, height=100):
    img = np.zeros((height, width, 3), dtype=np.uint8)
    cv2.putText(img, text, (10, height // 2 + 20), cv2.FONT_HERSHEY_SIMPLEX,
                1, (255, 255, 255), 2)
    return img

while True:
    ret, frame = cap.read()
    if not ret:
        continue

    frame = cv2.flip(frame, 1)
    h, w, _ = frame.shape
    img_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = hands.process(img_rgb)

    # Draw bounding box and instructions
    cv2.rectangle(frame, BOX_TOP_LEFT, BOX_BOTTOM_RIGHT, (0, 255, 0), 2)
    cv2.putText(frame, "Place hand inside the box", (BOX_TOP_LEFT[0], BOX_TOP_LEFT[1] - 10),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

    if results.multi_hand_landmarks:
        for hand_landmarks in results.multi_hand_landmarks:
            x_coords = [lm.x * w for lm in hand_landmarks.landmark]
            y_coords = [lm.y * h for lm in hand_landmarks.landmark]

            hand_min_x, hand_max_x = min(x_coords), max(x_coords)
            hand_min_y, hand_max_y = min(y_coords), max(y_coords)

            if (hand_min_x > BOX_TOP_LEFT[0] and hand_max_x < BOX_BOTTOM_RIGHT[0] and
                hand_min_y > BOX_TOP_LEFT[1] and hand_max_y < BOX_BOTTOM_RIGHT[1]):

                data = []
                for lm in hand_landmarks.landmark:
                    data.extend([lm.x, lm.y, lm.z])

                data = np.array(data).reshape((21, 3))
                wrist = data[0]
                data = data - wrist
                data = data.flatten()

                prediction = model.predict([data])[0]
                buffer.append(prediction)

                if len(buffer) == buffer.maxlen:
                    most_common = Counter(buffer).most_common(1)[0][0]

                    if most_common == last_prediction:
                        prediction_counter += 1
                    else:
                        prediction_counter = 0
                    last_prediction = most_common

                    if prediction_counter > CONFIRM_FRAMES:
                        if most_common == "space":
                            sentence += ' '
                        elif most_common in ["backspace", "del", "bksp"]:
                            sentence = sentence[:-1]
                        else:
                            sentence += most_common
                        buffer.clear()
                        prediction_counter = 0

            else:
                cv2.putText(frame, "Hand not fully inside the box", (10, h - 30),
                            cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
                buffer.clear()

            mp_draw.draw_landmarks(frame, hand_landmarks, mp_hands.HAND_CONNECTIONS)

        cv2.putText(frame, f'Prediction: {last_prediction}', (10, 40),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
    else:
        buffer.clear()
        last_prediction = ''

    # Show sentence in separate window
    sentence_img = create_sentence_image(sentence)
    cv2.imshow("Sentence", sentence_img)

    # Show camera feed window
    cv2.imshow("Sign Language Recognition", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
