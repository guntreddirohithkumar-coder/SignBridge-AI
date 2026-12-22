import cv2
import mediapipe as mp
import csv
import os

DATA_FILE = "hand_sign_data.csv"

mp_hands = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils

label = input("Enter the sign label (A, B, C...): ").upper().strip()

if len(label) != 1 or not label.isalpha():
    print("Please enter one alphabet letter.")
    exit()

cap = cv2.VideoCapture(0)

if not cap.isOpened():
    print("Camera could not be opened. Close other apps using the camera.")
    exit()

file_exists = os.path.exists(DATA_FILE)
saved_count = 0

with mp_hands.Hands(
    static_image_mode=False,
    max_num_hands=1,
    min_detection_confidence=0.7
) as hands:

    with open(DATA_FILE, "a", newline="") as file:
        writer = csv.writer(file)

        if not file_exists:
            writer.writerow(
                ["label"] +
                [f"{axis}{i}" for i in range(21)
                 for axis in ["x", "y", "z"]]
            )

        print(f"Show sign {label} to the camera.")
        print("Click the camera window, then press S to save, Q to quit.")

        while True:
            success, frame = cap.read()

            if not success:
                print("Could not read camera.")
                break

            frame = cv2.flip(frame, 1)
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            results = hands.process(rgb)

            hand_detected = bool(results.multi_hand_landmarks)

            if hand_detected:
                for hand_landmarks in results.multi_hand_landmarks:
                    mp_drawing.draw_landmarks(
                        frame,
                        hand_landmarks,
                        mp_hands.HAND_CONNECTIONS
                    )

            status_text = "Hand: YES" if hand_detected else "Hand: NO"
            cv2.putText(
                frame,
                f"Sign: {label} | {status_text} | Saved: {saved_count} | S/Q",
                (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (0, 255, 0) if hand_detected else (0, 0, 255),
                2
            )

            cv2.imshow("SIGNBRIDGE AI - Data Collection", frame)

            key = cv2.waitKey(1) & 0xFF

            if key in (ord("s"), ord("S")):
                if results.multi_hand_landmarks:
                    landmarks = results.multi_hand_landmarks[0]
                    row = [label]

                    for point in landmarks.landmark:
                        row.extend([point.x, point.y, point.z])

                    writer.writerow(row)
                    file.flush()
                    saved_count += 1
                    print(f"Sample {saved_count} saved for {label}")
                else:
                    print("No hand detected. Try again.")

            elif key in (ord("q"), ord("Q")):
                break

cap.release()
cv2.destroyAllWindows()

print(f"Data collection finished. Total saved this session: {saved_count}")