import argparse
import time
import cv2
import numpy as np

try:
    import easyocr
except Exception as e:
    print("Missing dependency: easyocr. Install with: pip install easyocr")
    raise


def main():
    parser = argparse.ArgumentParser(description="Real-time letter detection using EasyOCR")
    parser.add_argument("--camera", type=int, default=0, help="Camera index (default: 0)")
    parser.add_argument("--confidence", type=float, default=0.5, help="Confidence threshold (0-1)")
    parser.add_argument("--width", type=int, default=1000, help="Max width to resize frame for processing")
    parser.add_argument("--lang", type=str, default="en", help="Language for EasyOCR (default: en)")
    args = parser.parse_args()

    reader = easyocr.Reader([args.lang], gpu=False)

    cap = cv2.VideoCapture(args.camera)
    if not cap.isOpened():
        print(f"Error: Could not open camera {args.camera}.")
        return

    detection_enabled = True
    prev_time = time.time()

    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                print("Error: Could not read frame from camera.")
                break

            orig_h, orig_w = frame.shape[:2]

            # Resize for faster OCR while keeping aspect ratio
            if orig_w > args.width:
                scale = args.width / orig_w
                small = cv2.resize(frame, (int(orig_w * scale), int(orig_h * scale)))
            else:
                scale = 1.0
                small = frame.copy()

            display = frame.copy()

            if detection_enabled:
                # Convert to RGB for EasyOCR
                small_rgb = cv2.cvtColor(small, cv2.COLOR_BGR2RGB)
                results = reader.readtext(small_rgb)

                for (bbox, text, confidence) in results:
                    if confidence >= args.confidence:
                        (tl, tr, br, bl) = bbox
                        # scale coords back to original frame size
                        tl = (int(tl[0] / scale), int(tl[1] / scale))
                        br = (int(br[0] / scale), int(br[1] / scale))

                        cv2.rectangle(display, tl, br, (0, 255, 0), 2)
                        y = max(10, tl[1] - 10)
                        label = f"{text} ({confidence:.2f})"
                        cv2.putText(display, label, (tl[0], y), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

            # FPS display
            now = time.time()
            fps = 1.0 / (now - prev_time) if now != prev_time else 0.0
            prev_time = now
            cv2.putText(display, f"FPS: {fps:.1f}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)

            cv2.imshow('Letter Detection', display)

            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'):
                break
            elif key == ord('d'):
                detection_enabled = not detection_enabled
                print("Detection:", "on" if detection_enabled else "off")

    finally:
        cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
