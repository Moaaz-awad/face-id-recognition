import cv2
import os
person_name = input("put your name").strip()
save_path = f"persons/{person_name}"
os.makedirs(save_path, exist_ok=True)
cap = cv2.VideoCapture(0)
face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
count = 0
while count < 500:
    ret, frame = cap.read()
    if not ret:
        break
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    faces = face_cascade.detectMultiScale(gray, 1.1, 5)
    for (x, y, w, h) in faces:
        cv2.rectangle(frame, (x, y), (x+w, y+h), (0, 255, 0), 2)
        face = gray[y:y+h, x:x+w]
        face = cv2.resize(face, (150, 150))
        cv2.imwrite(f"{save_path}/{count}.jpg", face)
        count += 1
        print(f"[INFO] Saved image {count}")
    cv2.imshow("Collecting Faces", frame)
    if cv2.waitKey(1) == 27:
        break
cap.release()
cv2.destroyAllWindows()
