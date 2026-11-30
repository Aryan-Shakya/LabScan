# LAB 2: Color Space Conversion (RGB, HSV and YCrCb)

import cv2
import matplotlib.pyplot as plt

img_bgr = cv2.imread('img.jpg')

RGB = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
HSV = cv2.cvtColor(RGB, cv2.COLOR_BGR2HSV)
YCrCb = cv2.cvtColor(RGB, cv2.COLOR_BGR2YCrCb)

HSV_rgb = cv2.cvtColor(HSV, cv2.COLOR_HSV2RGB)
YCrCb_rgb = cv2.cvtColor(YCrCb, cv2.COLOR_YCrCb2RGB)

H, S, V = cv2.split(HSV)
Y, Cr, Cb = cv2.split(YCrCb)

plt.figure(figsize=(12, 8))
plt.subplot(1, 3, 1)
plt.imshow(RGB)
plt.title('RGB')

plt.subplot(1, 3, 2)
plt.imshow(HSV_rgb)
plt.title('HSV')

plt.subplot(1, 3, 3)
plt.imshow(YCrCb_rgb)
plt.title('YCrCb')

plt.show()
plt.tight_layout()

plt.figure(figsize=(12, 8))
plt.subplot(1, 3, 1)
plt.imshow(H, cmap='gray')
plt.title('H')

plt.subplot(1, 3, 2)
plt.imshow(S, cmap='gray')
plt.title('S')

plt.subplot(1, 3, 3)
plt.imshow(V, cmap='gray')
plt.title('V')

plt.tight_layout()
plt.show()

plt.figure(figsize=(12, 8))
plt.subplot(1, 3, 1)
plt.imshow(Y, cmap='gray')
plt.title('Y')

plt.subplot(1, 3, 2)
plt.imshow(Cr, cmap='gray')
plt.title('Cr')

plt.subplot(1, 3, 3)
plt.imshow(Cb, cmap='gray')
plt.title('Cb')

plt.tight_layout()
plt.show()

# Algorithm
# 1. Start the program.
# 2. Import OpenCV and Matplotlib libraries.
# 3. Read the input image.
# 4. Convert the image from BGR to RGB.
# 5. Convert the RGB image into HSV and YCrCb color spaces.
# 6. Separate the H, S, V channels from HSV.
# 7. Separate the Y, Cr, Cb channels from YCrCb.
# 8. Display all color spaces and their individual channels.
# 9. Stop the program.
