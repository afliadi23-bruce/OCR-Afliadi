import cv2
import easyocr
import numpy as np

# Initialize EasyOCR reader
reader = easyocr.Reader(['en'])

# Start video capture from camera
cap = cv2.VideoCapture(0)

if not cap.isOpened():
    print("Error: Could not open camera.")
    exit()

while True:
    ret, frame = cap.read()
    if not ret:
        print("Error: Could not read frame.")
        break

    # Preprocessing for better accuracy
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    gray = cv2.GaussianBlur(gray, (5, 5), 0)
    _, thresh = cv2.threshold(gray, 150, 255, cv2.THRESH_BINARY)

    # Convert thresholded image to RGB for EasyOCR
    frame_rgb = cv2.cvtColor(thresh, cv2.COLOR_GRAY2RGB)

    # Detect text in the preprocessed frame
    results = reader.readtext(frame_rgb)

    # Draw bounding boxes and text on the original frame
    for (bbox, text, confidence) in results:
        if confidence > 0.5:  # Filter low confidence detections
            # Filter to only letters and numbers
            filtered_text = ''.join(c for c in text if c.isalnum())
            if filtered_text:
                # Get bounding box coordinates
                (top_left, top_right, bottom_right, bottom_left) = bbox
                top_left = tuple(map(int, top_left))
                bottom_right = tuple(map(int, bottom_right))

                # Draw rectangle around detected text
                cv2.rectangle(frame, top_left, bottom_right, (0, 255, 0), 2)

                # Put the filtered detected text on the frame
                cv2.putText(frame, filtered_text, (top_left[0], top_left[1] - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)

    # Display the frame
    cv2.imshow('Letter and Number Detector', frame)

    # Break the loop on 'q' key press
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# Release the capture and close windows
cap.release()
cv2.destroyAllWindows()
