import cv2
import os
import numpy as np

data_path = 'data'
people_list = os.listdir(data_path)

labels = []
faces_data = []
label = 0

for name_dir in people_list:
    person_path = data_path + '/' + name_dir
    for file_name in os.listdir(person_path):
        labels.append(label)
        faces_data.append(cv2.imread(person_path + '/' + file_name, 0))
    label += 1

print("Entrenando modelo...")
face_recognizer = cv2.face.LBPHFaceRecognizer_create()
face_recognizer.train(faces_data, np.array(labels))
face_recognizer.write('modelo.xml')
print("Modelo entrenado y guardado como modelo.xml")
