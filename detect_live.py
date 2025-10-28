# detect_live.py
import streamlit as st
import cv2
import numpy as np
import time
from ultralytics import YOLO
import pygame
import os

# ---------- SETUP ----------
MODEL_PATH = "yolov8n.pt"
model = YOLO(MODEL_PATH)

# Initialize pygame mixer for playing sounds
pygame.mixer.init()

# Define file paths for sound effects
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
correct_sound_path = os.path.join(BASE_DIR, "correct.wav")
error_sound_path = os.path.join(BASE_DIR, "error.wav")
voice_sound_path = os.path.join(BASE_DIR, "success_voice.wav")

# Check if sound files exist
for sound_path in [correct_sound_path, error_sound_path, voice_sound_path]:
    if not os.path.exists(sound_path):
        st.warning(f"⚠ Missing sound file: {sound_path}")

# Load sounds
correct_sound = pygame.mixer.Sound(correct_sound_path)
error_sound = pygame.mixer.Sound(error_sound_path)
voice_sound = pygame.mixer.Sound(voice_sound_path)

# ---------- STREAMLIT UI ----------
st.set_page_config(page_title="Smart Object Verifier", layout="centered")
st.title("🎯 Smart Object Verifier")
st.markdown("This app checks if you're showing the correct object to the camera in real-time.")

# -------- USER INPUT SECTION --------
st.subheader("🧍 User Input")
target_object = st.text_input("Enter the object name you want to verify (e.g., 'cell phone')").strip()
start_button = st.button("▶ Start Verification")

# -------- CAMERA & DETECTION LOGIC --------
if start_button:
    if target_object == "":
        st.warning("⚠ Please enter an object name before starting.")
    else:
        st.success(f"✅ Target object set as: *{target_object}*")
        st.info("Starting camera... Show your object to the webcam.")

        cap = cv2.VideoCapture(0)
        time.sleep(1)
        placeholder = st.empty()
        message_placeholder = st.empty()

        correct_detected = False
        stable_count = 0  # ensure object is correctly detected a few times before stopping

        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                st.error("Camera not accessible. Check permissions.")
                break

            results = model(frame)
            annotated_frame = frame.copy()
            found_correct = False

            # Loop through detections
            for box in results[0].boxes:
                cls_id = int(box.cls[0])
                name = model.names[cls_id].lower()
                conf = float(box.conf[0])
                x1, y1, x2, y2 = map(int, box.xyxy[0])

                if target_object.lower() in name:
                    color = (0, 255, 0)  # Green for correct
                    label = f"{name} ✅ ({conf:.2f})"
                    found_correct = True
                else:
                    color = (0, 0, 255)  # Red for wrong
                    label = f"{name} ❌ ({conf:.2f})"

                # Draw rectangle and label
                cv2.rectangle(annotated_frame, (x1, y1), (x2, y2), color, 3)
                cv2.putText(annotated_frame, label, (x1, y1 - 10),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)

            # If correct detected in this frame, increment stability counter
            if found_correct:
                stable_count += 1
            else:
                stable_count = 0

            # If correct detected in 3 consecutive frames → consider it stable and stop
            if stable_count >= 3:
                correct_sound.play()
                message_placeholder.success(f"🎉 Correct object '{target_object}' detected! Verification complete.")
                placeholder.image(cv2.cvtColor(annotated_frame, cv2.COLOR_BGR2RGB), channels="RGB")

                # Play final voice message
                time.sleep(0.5)
                voice_sound.play()

                # Save the final frame as proof image
                final_path = os.path.join(BASE_DIR, f"verified_{target_object.replace(' ','_')}.jpg")
                cv2.imwrite(final_path, annotated_frame)
                st.success(f"📸 Saved verified image as: {final_path}")

                correct_detected = True
                break
            else:
                error_sound.play()
                message_placeholder.warning(f"🚫 Wrong object! Please show '{target_object}'.")

            # Show the live frame
            placeholder.image(cv2.cvtColor(annotated_frame, cv2.COLOR_BGR2RGB), channels="RGB")
            time.sleep(0.05)

        # Stop camera once done
        cap.release()

        if correct_detected:
            st.balloons()
            st.info("✅ Scanning stopped. Correct object verified successfully.")
        else:
            st.info("Camera stopped.")
