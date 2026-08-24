Student Attendance & Drowsiness Detection System
# Overview
This project integrates face recognition with drowsiness detection to monitor student activity in real time. It uses deep learning embeddings for face recognition and Haar cascades for eye detection. The system logs attendance and alerts when drowsiness is detected by triggering a beep sound.
# Features
Face Recognition: Identifies students by name and roll number using pre-trained embeddings.
Drowsiness Detection: Monitors eye activity with Haar cascades; triggers a beep when eyes remain closed.
Attendance Logging:
student.csv → stores only students present on the current day.
attendance.csv → maintains a full log of all students with status (Active/Not Active) and timestamp.
Real-Time Alerts: Displays “DROWSINESS DETECTED” on screen and plays a beep sound when eyes are closed.
# Tech Stack
Python
OpenCV (face detection, Haar cascades)
dlib / Caffe models (face embeddings)
NumPy, imutils (image processing)
winsound (audio alerts, Windows only)
