import cv2
import os
import numpy as np

dataPath = 'C:/Users/jesus/Desktop/Reconocimiento Facial/Data'
peopleList = os.listdir(dataPath)
print('Lista de personas: ', peopleList)

labels = []
facesData = []
label = 0

for nameDir in peopleList:
    personPath = dataPath + '/' + nameDir
    print('Leyendo las imágenes')

    for fileName in os.listdir(personPath):
        print('Rostros: ', nameDir + '/' + fileName)
        labels.append(label)
        facesData.append(cv2.imread(personPath + '/' + fileName, 0))
        image = cv2.imread(personPath + '/' + fileName, 0)
        # cv2.imshow('image', image)
        # cv2.waitKey(10)

    label = label + 1

#print('labels = ', labels)
#print('Número de etiquetas 0: ', np.count_nonzero(np.array(labels) == 0))

#face_recogizer = cv2.face.EigenFaceRecognizer_create()
#face_recogizer= cv2.face.FisherFaceRecognizer_create()
face_recogizer= cv2.face.LBPHFaceRecognizer_create()

#entrenado el reconocedor de rostros
print("entrenando...")
face_recogizer.train(facesData,np.array(labels))

# Almacenando el modelo obtenido
#face_recogizer.write('modeloFisherFace.xml')
#face_recogizer.write('modeloEigenFace.xml')
face_recogizer.write('modeloLBPHFace.xml')
print("modelo almacendado..")
