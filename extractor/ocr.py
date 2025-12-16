"""
ocr.py

Tesseract OCR wrapper utilities.

Provides:
- get_raw_text: simple OCR text extraction
- extract_text_data: detailed OCR with bounding boxes and confidences
- extract_words_list: convenience function to return list of (word, conf, bbox)
- configure_tesseract_path: helper to set tesseract executable path on Windows

Note:
- Ensure Tesseract binary is installed and available on PATH.
  On Windows, typical install path: "C:\\Program Files\\Tesseract-OCR\\tesseract.exe"
  If tesseract is not in PATH, call configure_tesseract_path() at runtime.
"""

from typing import Dict, List, Tuple, Optional
import pytesseract
from pytesseract import Output
import numpy as np
import cv2


def configure_tesseract_path(tesseract_cmd: str) -> None:
    """
    Configure the pytesseract tesseract_cmd (useful on Windows).
    Example:
        configure_tesseract_path(r"C:\Program Files\Tesseract-OCR\tesseract.exe")
    """
    pytesseract.pytesseract.tesseract_cmd = tesseract_cmd


def get_raw_text(image: np.ndarray, oem: int = 3, psm: int = 6, lang: Optional[str] = None) -> str:
    """
    Perform plain OCR and return extracted text as a single string.

    :param image: OpenCV image (grayscale or color)
    :param oem: OCR Engine mode (0..3) - default 3 (based on what Tesseract finds best)
    :param psm: Page Segmentation Mode - default 6 (assume a single uniform block of text)
    :param lang: Optional language code string e.g. 'eng' or 'eng+fra'
    :return: extracted text
    """
    config = f"--oem {oem} --psm {psm}"
    if lang:
        return pytesseract.image_to_string(image, lang=lang, config=config)
    return pytesseract.image_to_string(image, config=config)


def extract_text_data(image: np.ndarray, oem: int = 3, psm: int = 6, lang: Optional[str] = None) -> Dict:
    """
    Run pytesseract.image_to_data and return the dictionary output which contains:
      - 'level', 'page_num', 'block_num', 'par_num', 'line_num', 'word_num',
      - 'left', 'top', 'width', 'height', 'conf', 'text'

    :param image: OpenCV image
    :param oem: OCR Engine mode
    :param psm: Page segmentation mode
    :param lang: Optional language string
    :return: dict as returned by pytesseract (Output.DICT)
    """
    config = f"--oem {oem} --psm {psm}"
    if lang:
        return pytesseract.image_to_data(image, output_type=Output.DICT, config=config, lang=lang)
    return pytesseract.image_to_data(image, output_type=Output.DICT, config=config)


def extract_words_list(image: np.ndarray, min_confidence: int = 0, **kwargs) -> List[Tuple[str, int, Tuple[int, int, int, int]]]:
    """
    Convenience: return a list of tuples (word, confidence, (left, top, width, height))
    Filters out empty text entries and (optionally) low-confidence words.

    :param image: OpenCV image
    :param min_confidence: filter words with confidence < min_confidence (0-100)
    :param kwargs: passed to extract_text_data (oem, psm, lang)
    :return: list[(word, conf, (left,top,w,h))]
    """
    data = extract_text_data(image, **kwargs)
    words = []
    n = len(data.get('text', []))
    for i in range(n):
        text = data['text'][i].strip() if data['text'][i] is not None else ""
        conf_raw = data['conf'][i]
        try:
            conf = int(conf_raw)
        except Exception:
            # Sometimes Tesseract returns '-1' or strings; coerce safely
            try:
                conf = int(float(conf_raw))
            except Exception:
                conf = -1
        if not text:
            continue
        if conf < min_confidence:
            # still include low-confidence if user set min_confidence=0, otherwise skip
            continue
        left, top, w, h = data['left'][i], data['top'][i], data['width'][i], data['height'][i]
        words.append((text, conf, (left, top, w, h)))
    return words


def draw_bboxes_on_image(image: np.ndarray, words_data: List[Tuple[str, int, Tuple[int, int, int, int]]],
                         show_conf: bool = True, line_thickness: int = 1) -> np.ndarray:
    """
    Draw bounding boxes for OCR words on a copy of the image and return that image.
    Note: does not change original image.

    :param image: original OpenCV image (BGR or grayscale). If grayscale, convert to BGR for drawing.
    :param words_data: list from extract_words_list
    :param show_conf: whether to annotate confidence near each box
    :param line_thickness: rectangle thickness
    :return: image with boxes (BGR)
    """
    # Ensure BGR image for color drawing
    if len(image.shape) == 2 or image.shape[2] == 1:
        vis = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    else:
        vis = image.copy()

    for word, conf, bbox in words_data:
        left, top, w, h = bbox
        # green boxes (BGR)
        cv2.rectangle(vis, (left, top), (left + w, top + h), (0, 255, 0), line_thickness)
        label = word if not show_conf else f"{word} ({conf})"
        # put label above box (clamp to image)
        y_label = max(top - 6, 0)
        cv2.putText(vis, label, (left, y_label), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 0, 255), 1, cv2.LINE_AA)

    return vis
