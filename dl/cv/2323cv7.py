# LAB 7: Face Detection Using Haar Cascade Classifier

import cv2
from google.colab.patches import cv2_imshow
import urllib.request

import os
if not os.path.exists('haarcascade_frontalface_default.xml'):
    url = 'https://raw.githubusercontent.com/opencv/opencv/master/data/haarcascades/haarcascade_frontalface_default.xml'
    urllib.request.urlretrieve(url, 'haarcascade_frontalface_default.xml')

face_cascade = cv2.CascadeClassifier('haarcascade_frontalface_default.xml')

img = cv2.imread('face.jpg')
gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

faces = face_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(30, 30))

for (x, y, w, h) in faces:
    cv2.rectangle(img, (x, y), (x + w, y + h), (0, 255, 0), 2)

cv2_imshow(img)

# Algorithm
# 1. Start the program.
# 2. Import OpenCV and required libraries.
# 3. Load the Haar Cascade frontal face classifier.
# 4. Read the input face image.
# 5. Convert the image into grayscale.
# 6. Detect faces using the Haar Cascade classifier.
# 7. Draw rectangles around the detected faces.
# 8. Display the final image with detected faces.
# 9. Stop the program.
