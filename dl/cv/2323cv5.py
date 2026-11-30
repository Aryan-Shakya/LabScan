# LAB 5: Image Enhancement and Color-Based Segmentation

import cv2
import numpy as np
import matplotlib.pyplot as plt

image = cv2.imread('img.jpg')

rgb_image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
gray_image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

pseudo_image = cv2.applyColorMap(gray_image, cv2.COLORMAP_JET)

hsv_image = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
H, S, V = cv2.split(hsv_image)

V_enhanced = cv2.equalizeHist(V)
hsv_image_enhanced = cv2.merge((H, S, V_enhanced))
hsv_image_enhanced_RGB = cv2.cvtColor(hsv_image_enhanced, cv2.COLOR_HSV2RGB)

lower_green = np.array([35, 50, 50])
upper_green = np.array([85, 255, 255])
mask = cv2.inRange(hsv_image, lower_green, upper_green)
segmented_image = cv2.bitwise_and(image, image, mask=mask)
segmented_image_RGB = cv2.cvtColor(segmented_image, cv2.COLOR_BGR2RGB)

plt.figure(figsize=(12, 8))

plt.subplot(2, 3, 1)
plt.imshow(rgb_image)
plt.title('RGB Image')

plt.subplot(2, 3, 2)
plt.imshow(gray_image, cmap='gray')
plt.title('Gray Image')

plt.subplot(2, 3, 3)
plt.imshow(pseudo_image)
plt.title('Pseudo Color Transformation')

plt.subplot(2, 3, 4)
plt.imshow(hsv_image_enhanced_RGB)
plt.title('Full Color Enhancement')

plt.subplot(2, 3, 5)
plt.imshow(mask, cmap = 'gray')
plt.title('Green Mask')

plt.subplot(2, 3, 6)
plt.imshow(segmented_image_RGB)
plt.title('Color Based Segmented Image')

plt.tight_layout()
plt.show()

# Algorithm
# 1. Start the program.
# 2. Import OpenCV, NumPy and Matplotlib libraries.
# 3. Read the input image.
# 4. Convert the image into RGB and grayscale formats.
# 5. Apply pseudo-color transformation using a color map.
# 6. Convert the image into HSV color space.
# 7. Separate the H, S and V channels.
# 8. Apply histogram equalization to the V channel.
# 9. Define the lower and upper green color ranges.
# 10. Create a mask to detect green regions.
# 11. Apply the mask to obtain the segmented image.
# 12. Display all the processed images.
# 13. Stop the program.
