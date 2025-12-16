import cv2
import numpy as np
from PIL import Image

def preprocess_for_ocr(image_path: str):
    """
    Improved preprocessing for OCR on printed receipts/bills.
    Steps:
    1. Convert to grayscale
    2. Apply adaptive threshold (instead of fixed)
    3. Remove noise using morphology
    4. Slightly enlarge text using dilation
    5. Return a clean binary image for pytesseract
    """
    try:
        # Read image using OpenCV
        img = cv2.imread(image_path)

        if img is None:
            raise FileNotFoundError(f"Could not load image: {image_path}")

        # Convert to grayscale
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

        # Denoise slightly
        gray = cv2.fastNlMeansDenoising(gray, h=10)

        # Adaptive thresholding (better for uneven lighting)
        thresh = cv2.adaptiveThreshold(
            gray, 255,
            cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
            cv2.THRESH_BINARY,
            31, 15
        )

        # Morphological operations to enhance text
        kernel = np.ones((1, 1), np.uint8)
        processed = cv2.morphologyEx(thresh, cv2.MORPH_CLOSE, kernel)

        # Optional: increase contrast slightly
        processed = cv2.convertScaleAbs(processed, alpha=1.5, beta=0)

        # Save temporarily (for debugging)
        cv2.imwrite("processed_temp.png", processed)

        # Return PIL Image for pytesseract
        return Image.fromarray(processed)

    except Exception as e:
        print(f"[ERROR] Preprocessing failed: {e}")
        return None
