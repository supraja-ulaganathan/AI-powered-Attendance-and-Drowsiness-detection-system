import cv2
import imutils
import time
import csv
import os

detector = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")

Name = str(input("Enter your Name : "))
Roll_Number = str(input("Enter your Roll_Number : "))  # keep as string

dataset = 'dataset'
# ✅ Folder name only uses Name (not combined with roll number)
sub_data = Name
path = os.path.join(dataset, sub_data)

if not os.path.isdir(path):
    os.mkdir(path)
    print("Created folder:", sub_data)

# ✅ Store Name + Roll Number in student.csv with headers
file_exists = os.path.isfile('student.csv')
with open('student.csv', 'a', newline='') as csvFile:
    writer = csv.writer(csvFile)
    if not file_exists:
        writer.writerow(["Name", "RollNumber"])  # write header once
    writer.writerow([Name, Roll_Number])

print("Starting video stream...")
cam = cv2.VideoCapture(0)
time.sleep(2.0)
total = 0

while total < 40:   
    print(total)
    _, frame = cam.read()
    img = imutils.resize(frame, width=400)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    rects = detector.detectMultiScale(gray, scaleFactor=1.1,
                                      minNeighbors=5, minSize=(30, 30))

    for (x, y, w, h) in rects:
        cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 2)
        p = os.path.sep.join([path, "{}.png".format(str(total).zfill(5))])
        cv2.imwrite(p, img)
        total += 1

    cv2.imshow("Frame", frame)
    cv2.waitKey(1)

    if total >= 40:
        print("Reached 40 frames, stopping automatically...")
        break

cam.release()
cv2.destroyAllWindows()
