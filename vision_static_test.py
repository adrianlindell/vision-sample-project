import cv2 

# Reference: https://medium.com/@pkusolruangchai/detect-object-shapes-by-color-using-opencv-contours-7b52efad5e6a

##### HELPERS #####
def preprocessImage(img, fileName):
    # Convert to gray scale
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    cv2.imwrite(f'{IMG_PATH}/{fileName}_gray.png', gray)

    # Reduce noise
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    cv2.imwrite(f'{IMG_PATH}/{fileName}_blurred.png', blurred)

    # TODO: How to tune this value for different images?
    # img1 127, img4 200, img2 kinda 200, img3 nope
    _, threshold = cv2.threshold(blurred, 200, 255, cv2.THRESH_BINARY)
    cv2.imwrite(f'{IMG_PATH}/{fileName}_threshold.png', threshold)

    # TODO: Look into morphology to close any gaps in the shape

    return threshold

IMG_PATH = "./data"
IMG_NAME = f"{IMG_PATH}/img4.jpeg"
PATTERN_IMG_NAME = f"{IMG_PATH}/img4_pieces.png"

img = cv2.imread(IMG_NAME)
pattern_img = cv2.imread(PATTERN_IMG_NAME)

img = preprocessImage(img, 'img')
pattern_img = preprocessImage(pattern_img, 'pattern')

# Find contours
# TODO: What's the difference between the hierarchy contours
contours, _ = cv2.findContours(img, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
pattern_contours, _ = cv2.findContours(pattern_img, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
# TODO: Extract the pattern pieces and label the matched pattern shapes on the input image with text or color coding

# Convert from grayscale
img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
pattern_img = cv2.cvtColor(pattern_img, cv2.COLOR_GRAY2BGR)

# Match the pattern pieces to the image
MIN_AREA = 2000
for pc in pattern_contours:
    # Reduce noise
    area = cv2.contourArea(pc)
    if area < MIN_AREA:
        continue

    for c in contours:
        # Reduce noise
        area = cv2.contourArea(c)
        if area < MIN_AREA:
            continue

        # Find similar shapes (closer to zero means stronger match)
        similarity = cv2.matchShapes(c, pc, cv2.CONTOURS_MATCH_I1, 0.0)

        if similarity < 0.1:
            cv2.drawContours(img, [c], -1, (0, 0, 255), 3)

# Save and display the results
cv2.imwrite(f'{IMG_PATH}/output.png',img)
cv2.imwrite(f'{IMG_PATH}/output_pattern.png',pattern_img)
cv2.imshow('img',img)
cv2.waitKey(0)

# De-allocate any associated memory usage
cv2.destroyAllWindows()