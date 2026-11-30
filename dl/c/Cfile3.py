# LAB 3: Image Filtering and Edge Detection

import cv2
import matplotlib.pyplot as plt

image = cv2.imread("images.jpg")

if image is None:
    print("Error: Image not found!")
    exit()

gray_image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

gaussian_image = cv2.GaussianBlur(
    gray_image,
    (5, 5),
    0
)

sobel_x = cv2.Sobel(
    gaussian_image,
    cv2.CV_64F,
    1,
    0,
    ksize=3
)

sobel_y = cv2.Sobel(
    gaussian_image,
    cv2.CV_64F,
    0,
    1,
    ksize=3
)

sobel_magnitude = cv2.magnitude(
    sobel_x.astype("float32"),
    sobel_y.astype("float32")
)

sobel_magnitude = cv2.convertScaleAbs(sobel_magnitude)

canny_edges = cv2.Canny(
    gaussian_image,
    100,
    200
)

cv2.imwrite("grayscale.jpg", gray_image)

cv2.imwrite("gaussian_filtered.jpg", gaussian_image)

cv2.imwrite("sobel_edges.jpg", sobel_magnitude)

cv2.imwrite("canny_edges.jpg", canny_edges)

plt.figure(figsize=(12, 8))

plt.subplot(2, 3, 1)
plt.imshow(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
plt.title("Original Image")
plt.axis("off")

plt.subplot(2, 3, 2)
plt.imshow(gray_image, cmap="gray")
plt.title("Grayscale Image")
plt.axis("off")

plt.subplot(2, 3, 3)
plt.imshow(gaussian_image, cmap="gray")
plt.title("Gaussian Filter")
plt.axis("off")

plt.subplot(2, 3, 4)
plt.imshow(sobel_magnitude, cmap="gray")
plt.title("Sobel Edge Detection")
plt.axis("off")

plt.subplot(2, 3, 5)
plt.imshow(canny_edges, cmap="gray")
plt.title("Canny Edge Detection")
plt.axis("off")

plt.tight_layout()
plt.show()

print("Gaussian filtering, Sobel and Canny edge detection completed!")

# Algorithm
# 1. Start the program.
# 2. Import OpenCV and Matplotlib libraries.
# 3. Read the input image.
# 4. Convert the image into grayscale.
# 5. Apply Gaussian Blur to reduce noise.
# 6. Apply Sobel X and Sobel Y edge detection.
# 7. Calculate the magnitude of Sobel edges.
# 8. Apply Canny edge detection.
# 9. Save the processed images.
# 10. Display the original and processed images.
# 11. Stop the program.
