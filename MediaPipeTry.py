import cv2
import mediapipe as mp
import numpy as np
import tensorflow as tf
import pickle
import os
from sklearn.preprocessing import MinMaxScaler

# Load trained MLP model and label encoder
model = tf.keras.models.load_model("/Users/klnimri/Desktop/Senior Project/Senior project 2/Sign_language_translator/models/asl_mlp_model_new.h5")
model.compile(optimizer="adam", loss="categorical_crossentropy", metrics=["accuracy"])  # Fix for model.compile_metrics warning

# Load label encoder
with open("/Users/klnimri/Desktop/Senior Project/Senior project 2/Sign_language_translator/models/label_encoder.pkl", "rb") as f:
    label_encoder = pickle.load(f)

# Load the pre-trained scaler used during training (Handle missing file)
scaler_path = "/Users/klnimri/Desktop/Senior Project/Senior project 2/Sign_language_translator/models/scaler.pkl"
if os.path.exists(scaler_path):
    with open(scaler_path, "rb") as f:
        scaler = pickle.load(f)
    print("Scaler loaded successfully.")
else:
    print("⚠ Warning: scaler.pkl not found. Creating a new MinMaxScaler (may affect accuracy).")
    scaler = MinMaxScaler()

# Initialize MediaPipe Hands
mp_hands = mp.solutions.hands
mp_draw = mp.solutions.drawing_utils
hands = mp_hands.Hands(static_image_mode=False, max_num_hands=1, min_detection_confidence=0.5)

# Open webcam
cap = cv2.VideoCapture(0)

print("Starting real-time ASL detection...")

while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        break

    frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    result = hands.process(frame_rgb)

    if result.multi_hand_landmarks:
        for hand_landmarks in result.multi_hand_landmarks:
            mp_draw.draw_landmarks(frame, hand_landmarks, mp_hands.HAND_CONNECTIONS)

            # Extract 21 hand landmark coordinates (x, y)
            landmarks = []
            for lm in hand_landmarks.landmark:
                landmarks.append(lm.x)
                landmarks.append(lm.y)

            # Convert landmarks to NumPy array and normalize using the trained scaler
            landmarks = np.array(landmarks).reshape(1, -1)
            landmarks = scaler.transform(landmarks)

            # Predict the ASL letter
            prediction = model.predict(landmarks)
            predicted_index = np.argmax(prediction)

            # Debugging prints
            print("Predicted Raw Output:", prediction)
            print("Argmax Index:", predicted_index)
            print("Available Labels:", label_encoder.classes_)

            # Ensure the index is within range of label_encoder classes
            if predicted_index < len(label_encoder.classes_):
                predicted_label = label_encoder.inverse_transform([predicted_index])[0]
            else:
                predicted_label = "?"

            # Display the detected letter
            cv2.putText(frame, f"Detected: {predicted_label}", (50, 50),
                        cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2, cv2.LINE_AA)

    cv2.imshow("ASL Recognition", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()

print("Real-time ASL detection stopped.")
