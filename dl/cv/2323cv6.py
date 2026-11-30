# LAB 6: Feature Detection and Matching Using SIFT

import cv2
import matplotlib.pyplot as plt

img1 = cv2.imread('/content/left.png')
img2 = cv2.imread('/content/right.png')

gray1 = cv2.cvtColor(img1, cv2.COLOR_BGR2GRAY)
gray2 = cv2.cvtColor(img2, cv2.COLOR_BGR2GRAY)

sift = cv2.SIFT_create()
kp1, des1 = sift.detectAndCompute(gray1, None)
kp2, des2 = sift.detectAndCompute(gray2, None)

print("Left keypoints: ", len(kp1))
print("Right keypoints: ", len(kp2))

bf = cv2.BFMatcher()
matches = bf.knnMatch(des1, des2, k=2)

good = []
for m, n in matches:
    if m.distance < 0.75 * n.distance:
        good.append([m])

print("Good matches: ", len(good))

result = cv2.drawMatchesKnn(img1, kp1, img2, kp2, good, None, flags=2)

plt.figure(figsize=(12, 12))
plt.imshow(cv2.cvtColor(result, cv2.COLOR_BGR2RGB))
plt.title("Result")
plt.axis("off")
plt.show()

# Algorithm
# 1. Start the program.
# 2. Import OpenCV and Matplotlib libraries.
# 3. Read the left and right input images.
# 4. Convert both images into grayscale.
# 5. Create a SIFT detector.
# 6. Detect keypoints and calculate descriptors in both images.
# 7. Use Brute Force Matcher to match the descriptors.
# 8. Apply the ratio test to select good matches.
# 9. Draw the good matches between both images.
# 10. Display the final matching result.
# 11. Stop the program.
