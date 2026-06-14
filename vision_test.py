# OpenCV program to detect face in real time
# import libraries of python OpenCV 
# where its functionality resides
import cv2 

# capture frames from a camera
cap = cv2.VideoCapture(0)

# loop runs if capturing has been initialized.
while True: 

    # reads frames from a camera
    ret, img = cap.read() 

    # convert to gray scale of each frames
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    _, threshold = cv2.threshold(gray, 127, 255, cv2.THRESH_BINARY)
    
    # Find contours
    # What's the difference between the hierarchy contours
    contours, _ = cv2.findContours(threshold, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    cv2.drawContours(img, contours, -1, (0, 0, 255), 3)

    # Now match up the contour to the closest custom shape
    for c in contours:
        approx = cv2.approxPolyDP(c, 0.05 * cv2.arcLength(c, True), True)
        # Find center
        M = cv2.moments(c)
        if M['m00'] != 0:
            x = int(M['m10'] / M['m00'])
            y = int(M['m01'] / M['m00'])
            # Detect shape
            sides = len(approx)
            # if sides == 3:
            #     label = 'Triangle'
            label = None
            if sides == 4:
                label = 'Quadrilateral'
            # elif sides == 5:
            #     label = 'Pentagon'
            # elif sides == 6:
            #     label = 'Hexagon'
            # else:
            #     label = 'Circle'

            # Label the shape
            if label:
                cv2.putText(img, label, (x, y), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

    # Display an image in a window
    cv2.imshow('img',img)

    # Wait for Esc key to stop
    k = cv2.waitKey(30) & 0xff
    if k == 27:
        break

# Close the window
cap.release()

# De-allocate any associated memory usage
cv2.destroyAllWindows()