import cv2
import face_recognition
import os
import numpy as np
from datetime import datetime
import mediapipe as mp

# ----------------------------
# Load known faces
# ----------------------------
path = 'faces'
if not os.path.exists(path):
    os.makedirs(path)

images = []
classNames = []
myList = os.listdir(path)

for cl in myList:
    curImg = cv2.imread(f'{path}/{cl}')
    images.append(curImg)
    classNames.append(os.path.splitext(cl)[0])

def findEncodings(images):
    encodeList = []
    for img in images:
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        encode = face_recognition.face_encodings(img)[0]
        encodeList.append(encode)
    return encodeList

encodeListKnown = findEncodings(images)
print("✅ Face encodings complete...")

# ----------------------------
# Attendance logging
# ----------------------------
def markAttendance(name):
    with open('Attendance.csv','a') as f:
        now = datetime.now()
        dtString = now.strftime('%Y-%m-%d %H:%M:%S')
        f.write(f'{name},{dtString}\n')

attendance_enabled = False  # controlled by hand gestures

# ----------------------------
# Hand gesture setup
# ----------------------------
mpHands = mp.solutions.hands
hands = mpHands.Hands(min_detection_confidence=0.7, min_tracking_confidence=0.7)
mpDraw = mp.solutions.drawing_utils

def countFingers(hand):
    tips = [4, 8, 12, 16, 20]
    fingers = []
    if hand.landmark[tips[0]].x < hand.landmark[tips[0]-1].x:
        fingers.append(1)
    else:
        fingers.append(0)
    for id in range(1,5):
        if hand.landmark[tips[id]].y < hand.landmark[tips[id]-2].y:
            fingers.append(1)
        else:
            fingers.append(0)
    return fingers.count(1)

# ----------------------------
# Camera
# ----------------------------
cap = cv2.VideoCapture(0)

while True:
    success, img = cap.read()
    imgRGB = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    
    # Hand detection
    results = hands.process(imgRGB)
    if results.multi_hand_landmarks:
        for handLms in results.multi_hand_landmarks:
            mpDraw.draw_landmarks(img, handLms, mpHands.HAND_CONNECTIONS)
            fingerCount = countFingers(handLms)

            if fingerCount == 5:
                attendance_enabled = True
                cv2.putText(img, "Attendance ON", (50,50), cv2.FONT_HERSHEY_SIMPLEX, 1, (0,255,0), 3)
            elif fingerCount == 0:
                attendance_enabled = False
                cv2.putText(img, "Attendance OFF", (50,50), cv2.FONT_HERSHEY_SIMPLEX, 1, (0,0,255), 3)

    # Face recognition if enabled
    if attendance_enabled:
        imgS = cv2.resize(img,(0,0),None,0.25,0.25)
        imgS = cv2.cvtColor(imgS, cv2.COLOR_BGR2RGB)

        facesCurFrame = face_recognition.face_locations(imgS)
        encodesCurFrame = face_recognition.face_encodings(imgS, facesCurFrame)

        for encodeFace, faceLoc in zip(encodesCurFrame,facesCurFrame):
            matches = face_recognition.compare_faces(encodeListKnown, encodeFace)
            faceDis = face_recognition.face_distance(encodeListKnown, encodeFace)
            matchIndex = np.argmin(faceDis)

            if matches[matchIndex]:
                name = classNames[matchIndex].upper()
                y1,x2,y2,x1 = faceLoc
                y1, x2, y2, x1 = y1*4, x2*4, y2*4, x1*4
                cv2.rectangle(img,(x1,y1),(x2,y2),(0,255,0),2)
                cv2.putText(img,name,(x1,y1-10),cv2.FONT_HERSHEY_SIMPLEX,1,(0,255,0),2)
                markAttendance(name)

    cv2.imshow('FRAMES - Face & Gesture', img)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break
    if attendance_enabled:
        imgS = cv2.resize(img,(0,0),None,0.25,0.25)
        imgS = cv2.cvtColor(imgS, cv2.COLOR_BGR2RGB)

        facesCurFrame = face_recognition.face_locations(imgS)
        encodesCurFrame = face_recognition.face_encodings(imgS, facesCurFrame)

        for encodeFace, faceLoc in zip(encodesCurFrame,facesCurFrame):
            matches = face_recognition.compare_faces(encodeListKnown, encodeFace)
            faceDis = face_recognition.face_distance(encodeListKnown, encodeFace)

            if len(faceDis) > 0:
                matchIndex = np.argmin(faceDis)
                confidence = 1 - faceDis[matchIndex]  # closer = better

                if matches[matchIndex] and confidence > 0.6:  # threshold
                    name = classNames[matchIndex].upper()
                else:
                    name = "UNKNOWN"

                y1, x2, y2, x1 = faceLoc
                y1, x2, y2, x1 = y1*4, x2*4, y2*4, x1*4
                cv2.rectangle(img,(x1,y1),(x2,y2),(0,255,0),2)
                cv2.putText(img,name,(x1,y1-10),cv2.FONT_HERSHEY_SIMPLEX,1,(0,255,0),2)

                # Log only if not UNKNOWN
                if name != "UNKNOWN":
                    markAttendance(name)
