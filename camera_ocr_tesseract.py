import cv2
import pytesseract
import numpy as np
import os
from load_model import load_tesseract_model


def main(device=0):
    cap = cv2.VideoCapture(device)
    if not cap.isOpened():
        print("Error: Could not open camera.")
        return

    while True:
        ret, frame = cap.read()
        if not ret:
            print("Failed to read frame from camera.")
            break

        # Resize for speed (optional)
        h, w = frame.shape[:2]
        if w > 1000:
            frame = cv2.resize(frame, (1000, int(1000 * h / w)))

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        blur = cv2.GaussianBlur(gray, (5, 5), 0)

        # Use OTSU threshold to separate text
        _, thresh = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

        # Morphological operations to enhance text
        kernel = np.ones((2,2), np.uint8)
        thresh = cv2.morphologyEx(thresh, cv2.MORPH_CLOSE, kernel)

        # Run Tesseract OCR; restrict to letters only to improve accuracy, use PSM 8 for single word
        custom_config = r"--oem 3 --psm 8 -c tessedit_char_whitelist=ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz"
        data = pytesseract.image_to_data(thresh, output_type=pytesseract.Output.DICT, config=custom_config)

        n_boxes = len(data['level'])
        detected_texts = []
        for i in range(n_boxes):
            conf_str = str(data['conf'][i])
            conf = int(conf_str) if conf_str.isdigit() else -1
            text = data['text'][i].strip()
            if conf > 50 and text:
                (x, y, w, h) = (data['left'][i], data['top'][i], data['width'][i], data['height'][i])
                cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 2)
                cv2.putText(frame, f"{text} ({conf})", (x, y - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 200, 0), 2)
                detected_texts.append(f"{text} ({conf})")

        if detected_texts:
            print(f"Detected texts: {', '.join(detected_texts)}")

        cv2.imshow('Real-time Letter OCR', frame)

        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == '__main__':
    # Load Tesseract model for letter OCR
    load_tesseract_model()

    print('Tekan q untuk keluar.')
    main()
