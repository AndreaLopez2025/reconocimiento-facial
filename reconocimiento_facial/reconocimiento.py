import cv2
import os

face_recognizer = cv2.face.LBPHFaceRecognizer_create()
face_recognizer.read('modelo.xml')

image_paths = os.listdir('data')
cap = cv2.VideoCapture(0)

face_classif = cv2.CascadeClassifier('haarcascade_frontalface_default.xml')

while True:
    ret, frame = cap.read()
    if not ret:
        break

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    aux_frame = gray.copy()

    faces = face_classif.detectMultiScale(gray, 1.3, 5)

    for (x,y,w,h) in faces:
        rostro = aux_frame[y:y+h, x:x+w]
        rostro = cv2.resize(rostro,(150,150),interpolation=cv2.INTER_CUBIC)
        result = face_recognizer.predict(rostro)

        if result[1] < 70:
            cv2.putText(frame, image_paths[result[0]], (x,y-5),
            1, 1.3, (0,255,0), 2, cv2.LINE_AA)
        else:
            cv2.putText(frame, 'Desconocido', (x,y-5),
            1, 1.3, (0,0,255), 2, cv2.LINE_AA)

        cv2.rectangle(frame, (x,y),(x+w,y+h),(0,255,0),2)

    cv2.imshow('Reconocimiento Facial', frame)

    if cv2.waitKey(1) == 27:  # ESC para salir
        break

cap.release()
cv2.destroyAllWindows()
