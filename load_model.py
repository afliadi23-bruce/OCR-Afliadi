import pytesseract
import os

def load_tesseract_model():
    """
    Load and configure Tesseract OCR model for letter recognition.
    Sets the path to tesseract.exe if on Windows and not in PATH.
    """
    # If Tesseract is not in PATH, try a common install location on Windows
    if os.name == 'nt':
        common_path = r"C:\Program Files\Tesseract-OCR\tesseract.exe"
        if os.path.exists(common_path):
            pytesseract.pytesseract.tesseract_cmd = common_path
        else:
            print("Warning: Tesseract not found in common location. Ensure it's installed and in PATH.")

    # Test the setup
    try:
        version = pytesseract.get_tesseract_version()
        print(f"Tesseract version: {version}")
        print("Tesseract model loaded successfully for letter OCR.")
    except Exception as e:
        print(f"Error loading Tesseract: {e}")
        raise

    return pytesseract
