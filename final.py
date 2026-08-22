import cv2
import imutils
import time
import openpyxl
import csv
import numpy as np
import pickle
import winsound
import os
import mediapipe as mp
from scipy.spatial import distance as dist
from mediapipe.tasks.python import vision
import pandas as pd
from datetime import datetime, date
from collections import defaultdict

# -----------------------------
# Attendance setup
# -----------------------------
embeddingModel = "openface_nn4.small2.v1.t7"
recognizerFile = "output/recognizer.pickle"
labelEncFile = "output/le.pickle"
conf = 0.5

print("[INFO] loading face detector...")
prototxt = "model/deploy.prototxt"
model = "model/res10_300x300_ssd_iter_140000.caffemodel"
detector = cv2.dnn.readNetFromCaffe(prototxt, model)

print("[INFO] loading face recognizer...")
embedder = cv2.dnn.readNetFromTorch(embeddingModel)

recognizer = pickle.loads(open(recognizerFile, "rb").read())
le = pickle.loads(open(labelEncFile, "rb").read())

# -----------------------------
# Mediapipe Face Landmarker setup
# -----------------------------
model_path = "face_landmarker.task"
base_options = mp.tasks.BaseOptions(model_asset_path=model_path)
options = vision.FaceLandmarkerOptions(
    base_options=base_options,
    num_faces=1,
    output_face_blendshapes=False,
    output_facial_transformation_matrixes=False
)
face_landmarker = vision.FaceLandmarker.create_from_options(options)

# EAR threshold
EAR_THRESH = 0.25
closed_frames = 0
closed_thresh = 150   # 5 seconds at ~30 fps
frequency = 1000
duration = 1500

# -----------------------------
# Video stream
# -----------------------------
print("[INFO] starting video stream...")
cam = cv2.VideoCapture(0)
time.sleep(1.0)

# -----------------------------
# Helpers
# -----------------------------
deactive_count = defaultdict(int)  # track deactive counts per student

def update_student(name, roll_number, status):
    today = date.today().strftime("%Y-%m-%d")
    timestamp = datetime.now().strftime("%H:%M:%S")

    # --- students.xlsx ---
    if status == "Not Active":
        deactive_count[name] += 1
        if deactive_count[name] > 5:
            final_status = "Deactive"
        else:
            final_status = "Active"
    else:
        final_status = "Active"

    df_students = pd.DataFrame([[name, roll_number, final_status, today]],
                               columns=["Name", "RollNumber", "Status", "Date"])
    if not os.path.isfile("students.xlsx"):
        df_students.to_excel("students.xlsx", index=False)
    else:
        old = pd.read_excel("students.xlsx")
        old = old[~((old["Name"] == name) & (old["Date"] == today))]
        new = pd.concat([old, df_students], ignore_index=True)
        new.to_excel("students.xlsx", index=False)

    # --- attendance.xlsx ---
    df_attendance = pd.DataFrame([[name, roll_number, status, today]],
                                 columns=["Name", "RollNumber", "Status", "Date"])
    if not os.path.isfile("attendance.xlsx"):
        df_attendance.to_excel("attendance.xlsx", index=False)
    else:
        old = pd.read_excel("attendance.xlsx")
        new = pd.concat([old, df_attendance], ignore_index=True)
        new.to_excel("attendance.xlsx", index=False)

    # --- attendance_log.xlsx ---
    if status == "Not Active":
        df_log = pd.DataFrame([[name, roll_number, status, timestamp]],
                              columns=["Name", "RollNumber", "Status", "Time"])
        if not os.path.isfile("attendance_log.xlsx"):
            df_log.to_excel("attendance_log.xlsx", index=False)
        else:
            old = pd.read_excel("attendance_log.xlsx")
            new = pd.concat([old, df_log], ignore_index=True)
            new.to_excel("attendance_log.xlsx", index=False)

def eye_aspect_ratio(landmarks, eye_indices, w, h):
    pts = [(int(landmarks[i].x * w), int(landmarks[i].y * h)) for i in eye_indices]
    A = dist.euclidean(pts[1], pts[5])
    B = dist.euclidean(pts[2], pts[4])
    C = dist.euclidean(pts[0], pts[3])
    ear = (A + B) / (2.0 * C)
    return ear

# -----------------------------
# Main loop
# -----------------------------
while True:
    ret, frame = cam.read()
    if not ret:
        break
    frame = imutils.resize(frame, width=600)
    (h, w) = frame.shape[:2]

    # Face detection
    imageBlob = cv2.dnn.blobFromImage(
        cv2.resize(frame, (300, 300)), 1.0, (300, 300),
        (104.0, 177.0, 123.0), swapRB=False, crop=False)

    detector.setInput(imageBlob)
    detections = detector.forward()

    for i in range(0, detections.shape[2]):
        confidence = detections[0, 0, i, 2]
        if confidence > conf:
            box = detections[0, 0, i, 3:7] * np.array([w, h, w, h])
            (startX, startY, endX, endY) = box.astype("int")

            face = frame[startY:endY, startX:endX]
            (fH, fW) = face.shape[:2]
            if fW < 20 or fH < 20:
                continue

            # Embedding + recognition
            faceBlob = cv2.dnn.blobFromImage(face, 1.0 / 255, (96, 96),
                                             (0, 0, 0), swapRB=True, crop=False)
            embedder.setInput(faceBlob)
            vec = embedder.forward()

            preds = recognizer.predict_proba(vec)[0]
            j = np.argmax(preds)
            name = le.classes_[j]

            # Roll number lookup
            Roll_Number = "Unknown"
            try:
                with open("student.csv", "r") as csvFile:
                    reader = csv.reader(csvFile)
                    next(reader, None)  # skip header
                    for row in reader:
                        if len(row) >= 2 and name.strip().lower() == row[0].strip().lower():
                            Roll_Number = row[1].strip()
                            break
            except FileNotFoundError:
                pass

            # Show name + roll number
            text = "{} : {}".format(name, Roll_Number)
            y = startY - 10 if startY - 10 > 10 else startY + 10
            cv2.rectangle(frame, (startX, startY), (endX, endY),
                          (0, 0, 255), 2)
            cv2.putText(frame, text, (startX, y),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)

            # -----------------------------
            # Mediapipe EAR-based drowsiness
            # -----------------------------
            rgb_face = cv2.cvtColor(face, cv2.COLOR_BGR2RGB)
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_face)
            result = face_landmarker.detect(mp_image)

            if result.face_landmarks:
                landmarks = result.face_landmarks[0]

                LEFT_EYE = [33, 160, 158, 133, 153, 144]
                RIGHT_EYE = [362, 385, 387, 263, 373, 380]

                leftEAR = eye_aspect_ratio(landmarks, LEFT_EYE, fW, fH)
                rightEAR = eye_aspect_ratio(landmarks, RIGHT_EYE, fW, fH)
                ear = (leftEAR + rightEAR) / 2.0

                if ear < EAR_THRESH:
                    closed_frames += 1
                    if closed_frames >= closed_thresh:
                        status = "Not Active"
                        cv2.putText(frame, "DROWSINESS DETECTED", (10, 60),
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
                        cv2.putText(frame, f"Status: {status}", (10, 90),
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
                        winsound.Beep(frequency, duration)
                        update_student(name, Roll_Number, status)
                        closed_frames = 0
                else:
                    closed_frames = 0
                    status = "Active"
                    cv2.putText(frame, f"Status: {status}", (10, 90),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
                    update_student(name, Roll_Number, status)

    cv2.imshow("Frame", frame)
    key = cv2.waitKey(1) & 0xFF
    if key == 27:# ESC to quit
        break

cam.release()
cv2.destroyAllWindows()

