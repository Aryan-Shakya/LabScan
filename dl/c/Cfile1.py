# LAB 1: Image Loading, Grayscale Conversion and Image Sampling

import cv2
import matplotlib.pyplot as plt

img = cv2.imread('img.jpg')
if img is None:
  print("Error")
else:
  print("Uploaded")

RGB_img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
gray_img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

height, width = img.shape[:2]

sampled_50 = cv2.resize(img, (width // 2, height // 2))
sampled_25 = cv2.resize(img, (width // 4, height // 4))

sampled_50_rgb = cv2.cvtColor(sampled_50, cv2.COLOR_BGR2RGB)
sampled_25_rgb = cv2.cvtColor(sampled_25, cv2.COLOR_BGR2RGB)

plt.figure(figsize=(12, 8))

plt.subplot(2, 2, 1)
plt.imshow(RGB_img)
plt.title(f'Original: {width} x {height}')
plt.axis('off')

plt.subplot(2, 2, 2)
plt.imshow(gray_img, cmap='gray')
plt.title('Gray Image')
plt.axis('off')

plt.subplot(2, 2, 3)
plt.imshow(sampled_50_rgb)
plt.title(f'Sampled 50%: {width//2} x {height//2}')
plt.axis('off')

plt.subplot(2, 2, 4)
plt.imshow(sampled_25_rgb)
plt.title(f'Sampled 25%: {width//4} x {height//4}')
plt.axis('off')

plt.tight_layout()
plt.show()

# Algorithm
# 1. Start the program.
# 2. Import OpenCV and Matplotlib libraries.
# 3. Read the input image.
# 4. Check whether the image is loaded successfully.
# 5. Convert the original image into RGB format.
# 6. Convert the image into grayscale.
# 7. Reduce the image size to 50% and 25% using resizing.
# 8. Display the original, grayscale and sampled images.
# 9. Stop the program.
