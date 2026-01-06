import cv2
import pytesseract
import numpy as np
from load_model import load_tesseract_model

# Load Tesseract model for letter OCR
load_tesseract_model()

# Buka kamera
cap = cv2.VideoCapture(0)

# Periksa apakah kamera berhasil dibuka
if not cap.isOpened():
    print("Peringatan: Kamera default (0) tidak terbuka. Mencoba indeks lain...")
    # coba kamera kedua
    cap = cv2.VideoCapture(1)
    if not cap.isOpened():
        print("Error: Tidak dapat membuka kamera. Periksa izin kamera, kabel, atau indeks perangkat.")
        raise SystemExit(1)

# Set ukuran frame yang khas (opsional)
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

print("Tekan 'q' untuk keluar")

while True:
    ret, frame = cap.read()
    if not ret:
        break

    # Preprocessing agar OCR lebih akurat
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    gray = cv2.GaussianBlur(gray, (5, 5), 0)
    _, thresh = cv2.threshold(gray, 150, 255, cv2.THRESH_BINARY)

    # OCR hanya huruf & angka
    custom_config = r'-c tessedit_char_whitelist=ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789 --psm 6'
    text = pytesseract.image_to_string(thresh, config=custom_config)

    # Tampilkan hasil deteksi di layar
    cv2.putText(frame, f"Teks: {text.strip()}",
                (10, 30), cv2.FONT_HERSHEY_SIMPLEX,
                0.7, (0, 255, 0), 2)

    cv2.imshow("Deteksi Huruf dan Angka", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
