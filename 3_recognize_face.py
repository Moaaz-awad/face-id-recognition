import cv2
import pickle

recognizer = cv2.face.LBPHFaceRecognizer_create()
recognizer.read("trainer.yml")
with open("names.pkl", "rb") as f:
    name_map = pickle.load(f)

face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
cap = cv2.VideoCapture(0)
confirmed_known = 0
confirmed_unknown = 0

while True:
    ret, frame = cap.read()
    if not ret:
        break

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    faces = face_cascade.detectMultiScale(gray, 1.1, 5)

    for (x, y, w, h) in faces:
        roi = gray[y:y+h, x:x+w]
        roi = cv2.resize(roi, (150, 150))
        label, confidence = recognizer.predict(roi)

        if confidence < 70:
            name = name_map.get(label, "Unknown")
            cv2.rectangle(frame, (x, y), (x+w, y+h), (0, 255, 0), 2)
            cv2.putText(frame, name, (x, y-10), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0,255,0), 2)

            if name != 'Unknown':
                confirmed_known += 1
                confirmed_unknown = 0  
                print(f" check ({confirmed_known}/5)")

                if confirmed_known >= 5:
                    print(f"welcome {name}")
                    confirmed_known = 0
         
        else:
            print("unknown")
            cv2.rectangle(frame, (x, y), (x+w, y+h), (0, 0, 255), 2)
            cv2.putText(frame, "Unknown", (x, y-10), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0,0,255), 2)
            confirmed_known = 0
            confirmed_unknown += 1
            if confirmed_unknown >= 5:
                print("unknown detected")
                confirmed_unknown = 0

    cv2.imshow("Face Recognition", frame)
    if cv2.waitKey(1) == 27:
        break
cap.release()
cv2.destroyAllWindows()
#python 3_recognize_face.py
