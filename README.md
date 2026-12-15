# AI-Powered Attendance and Drowsiness Detection System

A computer vision project that recognizes students by face, records attendance, and monitors alertness in real time using eye closure detection.

## Overview

The system combines:

- **Face detection:** OpenCV DNN (ResNet-10 SSD, Caffe model)
- **Face recognition:** OpenFace `nn4.small2.v1` embeddings (128-d) + a linear **SVM (SVC)** classifier
- **Drowsiness detection:** MediaPipe Face Landmarker + **Eye Aspect Ratio (EAR)**
- **Alerts and logging:** on-screen warning, a beep sound, and Excel/CSV records

## Features

- **Dataset creation:** captures 40 face images per student from the webcam and saves the student's name and roll number to `student.csv`.
- **Face recognition:** identifies the student and shows `Name : RollNumber` on the video feed.
- **Drowsiness detection:** if the average EAR stays below `0.25` for 150 consecutive frames (about 5 seconds at 30 fps), the student is marked **Not Active**. The screen shows "DROWSINESS DETECTED" and a beep plays.
- **Attendance logging (Excel):**
  - `students.xlsx`: one row per student per day with the current status. A student becomes **Deactive** after more than 5 "Not Active" events; otherwise the status is **Active**.
  - `attendance.xlsx`: status records with the date.
  - `attendance_log.xlsx`: timestamped log of every "Not Active" (drowsiness) event.
- `student.csv` is the student registry (Name, RollNumber) used for the roll-number lookup.

## Project structure

```
├── 1_datasetCreation.py          # Capture face images + register student
├── 2_preprocessingEmbeddings.py  # Detect faces, extract OpenFace embeddings
├── 3_trainingFaceML.py           # Train SVM classifier + label encoder
├── final.py                      # Real-time recognition, drowsiness detection, logging
├── model/
│   ├── deploy.prototxt
│   └── res10_300x300_ssd_iter_140000.caffemodel
├── openface_nn4.small2.v1.t7     # Embedding model (project root)
├── face_landmarker.task          # MediaPipe landmark model (project root)
├── dataset/                      # Created by you; one sub-folder per student
└── output/                       # Created by you; stores embeddings, recognizer, label encoder
```

> Make sure the embedding model file is named exactly `openface_nn4.small2.v1.t7` (with dots), as the scripts expect.

## Requirements

- Windows (the alert uses `winsound`)
- Python 3.9+
- A webcam

```bash
pip install opencv-python imutils numpy scipy scikit-learn mediapipe pandas openpyxl
```

## How to run

1. Create the `dataset` and `output` folders in the project directory.
2. **Register a student** (repeat for each student):
   ```bash
   python 1_datasetCreation.py
   ```
   Enter the name and roll number and face the camera until 40 images are captured.
3. **Extract embeddings:**
   ```bash
   python 2_preprocessingEmbeddings.py
   ```
4. **Train the classifier:**
   ```bash
   python 3_trainingFaceML.py
   ```
5. **Start the system:**
   ```bash
   python final.py
   ```
   Press `Esc` to quit.

## How it works

1. The SSD face detector finds faces in each frame.
2. The face crop is passed through the OpenFace model to get a 128-d embedding.
3. The SVM predicts the student, and the roll number is looked up in `student.csv`.
4. MediaPipe detects eye landmarks, and EAR is computed for both eyes.
5. Prolonged low EAR triggers the drowsiness alert and updates the attendance files.

## Tech stack

- Python
- OpenCV (DNN face detection, Haar cascade for dataset capture)
- OpenFace (Torch) embeddings
- scikit-learn (SVC, LabelEncoder)
- MediaPipe Face Landmarker
- NumPy, SciPy, pandas, openpyxl, imutils
- winsound (Windows only)

## Limitations

- Windows only because of `winsound`.
- Recognition always picks the closest registered student, so there is no "Unknown person" rejection.
- Detection accuracy depends on lighting, camera angle and the number of training images.
- Attendance files are rewritten frequently, which can slow the video feed on lower-end machines.
- Intended for a single face in view at a time.

## Privacy note

The `dataset/` folder contains students' face images. Do not upload it to a public repository, and get consent before collecting face data.
