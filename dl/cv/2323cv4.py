# LAB 4: Image Thresholding and Morphological Operations

import cv2
import numpy as np
import matplotlib.pyplot as plt
from google.colab import files

uploaded = files.upload()
filename = next(iter(uploaded))
img = cv2.imread(filename, cv2.IMREAD_GRAYSCALE)

blur = cv2.GaussianBlur(img, (5, 5), 0)

_, otsu = cv2.threshold(
    blur, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU
)

kernel = np.ones((3, 3), np.uint8)

opening = cv2.morphologyEx(
    otsu, cv2.MORPH_OPEN, kernel
)

closing = cv2.morphologyEx(
    opening, cv2.MORPH_CLOSE, kernel
)

plt.figure(figsize=(12, 8))

plt.subplot(2, 2, 1)
plt.imshow(img, cmap="gray")
plt.title("Original")
plt.axis("off")

plt.subplot(2, 2, 2)
plt.imshow(otsu, cmap="gray")
plt.title("OTSU")
plt.axis("off")

plt.subplot(2, 2, 3)
plt.imshow(opening, cmap="gray")
plt.title("Opening")
plt.axis("off")

plt.subplot(2, 2, 4)
plt.imshow(closing, cmap="gray")
plt.title("Closing")
plt.axis("off")

plt.show()

# Algorithm
# 1. Start the program.
# 2. Import OpenCV, NumPy and Matplotlib libraries.
# 3. Upload and read the input image in grayscale.
# 4. Apply Gaussian Blur to reduce noise.
# 5. Apply Otsu's thresholding to convert the image into binary form.
# 6. Create a 3×3 kernel.
# 7. Apply morphological opening to remove small noise.
# 8. Apply morphological closing to fill small holes.
# 9. Display the original, thresholded, opened and closed images.
# 10. Stop the program.
