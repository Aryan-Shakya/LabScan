# LAB 8: Image Classification and Object Detection Using MobileNetV2 and YOLOv8

!pip install ultralytics
import numpy as np
import tensorflow as tf
import matplotlib.pyplot as plt

from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.applications.mobilenet_v2 import (
 preprocess_input, decode_predictions
)
from ultralytics import YOLO
from google.colab import files
from PIL import Image
model = MobileNetV2(weights='imagenet')
print("MobileNetV2 CNN Model Loaded Successfully")
uploaded = files.upload()
filename = next(iter(uploaded))
img = Image.open(filename).convert('RGB')
plt.imshow(img)
plt.axis('off')
plt.title("Input Image")
plt.show()
img_resized = img.resize((224, 224))
img_array = np.array(img_resized)
img_array = np.expand_dims(img_array, axis=0)
img_array = preprocess_input(img_array)
predictions = model.predict(img_array)
results = decode_predictions(predictions, top=5)
print("CNN Object Recognition Results:")

for result in results[0]:
 print(result[1], ":", round(result[2] * 100, 2), "%")
yolo_model = YOLO('yolov8n.pt')
print("YOLOv8 Model Loaded Successfully")
detection_results = yolo_model.predict(
 source=filename,
 conf=0.25
)
print("Object Detection Completed Successfully")
result_image = detection_results[0].plot()
plt.figure(figsize=(10, 8))
plt.imshow(result_image[:, :, ::-1])
plt.axis('off')
plt.title("YOLOv8 Object Detection")
plt.show()

# Algorithm
# 1. Start the program.
# 2. Install and import the required libraries.
# 3. Load the pre-trained MobileNetV2 CNN model.
# 4. Upload and display the input image.
# 5. Resize the image to 224 × 224 pixels.
# 6. Convert the image into an array and preprocess it.
# 7. Predict the objects using MobileNetV2.
# 8. Display the top 5 classification results with confidence scores.
# 9. Load the pre-trained YOLOv8 model.
# 10. Perform object detection on the input image.
# 11. Draw bounding boxes around the detected objects.
# 12. Display the final object detection image.
# 13. Stop the program.
