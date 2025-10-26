import cv2
import numpy as np
import os
import mediapipe as mp

DATA_DIR = './data'

if not os.path.exists(DATA_DIR):
    os.makedirs(DATA_DIR)

LABELS = [chr(i) for i in range(65, 91)] + ['space', 'del']  # A-Z + space + backspace
for label in LABELS:
    dir_path = os.path.join(DATA_DIR, label)
    if not os.path.exists(dir_path):
        os.makedirs(dir_path)

mp_hands = mp.solutions.hands
hands = mp_hands.Hands(static_image_mode=False, max_num_hands=1, min_detection_confidence=0.7)
mp_drawing = mp.solutions.drawing_utils

cap = cv2.VideoCapture(0)

current_label = 0
count = 0

# Define bounding box coordinates (you can adjust these)
BOX_TOP_LEFT = (200, 100)
BOX_BOTTOM_RIGHT = (500, 400)

print(f"Press 'c' to auto-capture 100 samples for {LABELS[current_label]}")
print("Press 'n' to move to next label")
print("Press 'q' to quit")

while True:
    ret, frame = cap.read()
    if not ret:
        continue

    frame = cv2.flip(frame, 1)
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    result = hands.process(rgb)

    # Draw bounding box
    cv2.rectangle(frame, BOX_TOP_LEFT, BOX_BOTTOM_RIGHT, (0, 255, 0), 2)
    cv2.putText(frame, "Place hand inside the box", (BOX_TOP_LEFT[0], BOX_TOP_LEFT[1] - 10),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

    if result.multi_hand_landmarks:
        for hand_landmarks in result.multi_hand_landmarks:
            mp_drawing.draw_landmarks(frame, hand_landmarks, mp_hands.HAND_CONNECTIONS)

    label_text = f"Label: {LABELS[current_label]}  Count: {count}"
    cv2.putText(frame, label_text, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 0, 0), 2)
    cv2.imshow("Frame", frame)

    key = cv2.waitKey(1)

    # Automatically collect 100 samples
    if key == ord('c'):
        samples_to_collect = 100
        collected = 0
        print(f"\nCollecting {samples_to_collect} samples for '{LABELS[current_label]}'...")

        while collected < samples_to_collect:
            ret, frame = cap.read()
            if not ret:
                continue

            frame = cv2.flip(frame, 1)
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            result = hands.process(rgb)

            # Draw bounding box
            cv2.rectangle(frame, BOX_TOP_LEFT, BOX_BOTTOM_RIGHT, (0, 255, 0), 2)
            cv2.putText(frame, "Place hand inside the box", (BOX_TOP_LEFT[0], BOX_TOP_LEFT[1] - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

            if result.multi_hand_landmarks:
                hand_landmarks = result.multi_hand_landmarks[0]

                # Calculate bounding box of the detected hand landmarks
                h, w, _ = frame.shape
                x_coords = [lm.x * w for lm in hand_landmarks.landmark]
                y_coords = [lm.y * h for lm in hand_landmarks.landmark]

                hand_min_x, hand_max_x = min(x_coords), max(x_coords)
                hand_min_y, hand_max_y = min(y_coords), max(y_coords)

                # Check if hand bounding box is inside the capture box
                if (hand_min_x > BOX_TOP_LEFT[0] and hand_max_x < BOX_BOTTOM_RIGHT[0] and
                    hand_min_y > BOX_TOP_LEFT[1] and hand_max_y < BOX_BOTTOM_RIGHT[1]):

                    data = []
                    for lm in hand_landmarks.landmark:
                        data.extend([lm.x, lm.y, lm.z])
                    data = np.array(data).reshape((21, 3))
                    wrist = data[0]
                    data = data - wrist  # Normalize using wrist
                    data = data.flatten()

                    label = LABELS[current_label]
                    file_path = os.path.join(DATA_DIR, label, f'{count}.npy')
                    np.save(file_path, data)
                    print(f"Saved: {file_path}")
                    count += 1
                    collected += 1
                else:
                    cv2.putText(frame, "Hand not fully inside the box", (10, 450),
                                cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)

                mp_drawing.draw_landmarks(frame, hand_landmarks, mp_hands.HAND_CONNECTIONS)

            cv2.imshow("Frame", frame)
            cv2.waitKey(50)  # small delay to prevent identical frames

        print(f"Finished collecting {samples_to_collect} samples for '{LABELS[current_label]}'.")

    elif key == ord('n'):
        current_label = (current_label + 1) % len(LABELS)
        count = len(os.listdir(os.path.join(DATA_DIR, LABELS[current_label])))
        print(f"\nSwitched to label: {LABELS[current_label]}. Existing samples: {count}")

    elif key == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
