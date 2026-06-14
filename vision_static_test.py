# OpenCV program to detect face in real time
# import libraries of python OpenCV 
# where its functionality resides
import cv2 

# Reference: https://medium.com/@pkusolruangchai/detect-object-shapes-by-color-using-opencv-contours-7b52efad5e6a

IMG_PATH = r"./data/img1.jpg"
img = cv2.imread(IMG_PATH)

# convert to gray scale of each frames
gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

# Reduce noise
blurred = cv2.GaussianBlur(gray, (5, 5), 0)

# img1 127, img4 200, img2 kinda 200, img3 nope
# How to tune this value for different light settings?
_, threshold = cv2.threshold(blurred, 127, 255, cv2.THRESH_BINARY)

# Find contours
# What's the difference between the hierarchy contours
contours, _ = cv2.findContours(threshold, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)

MIN_AREA = 2000
for c in contours:
    # Reduce noise
    area = cv2.contourArea(c)
    if area < MIN_AREA:
        continue

    cv2.drawContours(img, c, -1, (0, 0, 255), 3)

# Display an image in a window
cv2.imshow('img',img)
cv2.waitKey(0)

# De-allocate any associated memory usage
cv2.destroyAllWindows()