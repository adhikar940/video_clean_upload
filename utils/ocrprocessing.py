import logging
from typing import Optional, Dict, Any, Tuple, Union
import numpy as np

# Configure logger
logger = logging.getLogger(__name__)


class OCRProcessing:
    """
    OCR Processing utility class using RapidOCR (with PaddleOCR / EasyOCR fallbacks)
    for text extraction and langdetect for language detection.
    """

    def __init__(self, default_lang: str = 'en', use_angle_cls: bool = True, engine: str = 'auto'):
        """
        Initialize the OCRProcessing instance.

        :param default_lang: Language code for OCR initialization (e.g., 'en', 'hi', 'ch').
        :param use_angle_cls: Whether to use text orientation classification.
        :param engine: OCR engine to use ('auto', 'rapidocr', 'paddleocr', 'easyocr').
        """
        self.default_lang = default_lang
        self.use_angle_cls = use_angle_cls
        self.engine_name = engine
        self._ocr_engine = None
        self._active_engine = None

    @property
    def ocr_engine(self):
        """
        Lazy loader for OCR engine with fallback support.
        Prefers RapidOCR (ONNX-based PP-OCR, compatible with Python 3.13+ / 3.14+ without paddlepaddle).
        """
        if self._ocr_engine is None:
            engines_to_try = []
            if self.engine_name != 'auto':
                engines_to_try.append(self.engine_name)
            else:
                engines_to_try = ['rapidocr', 'paddleocr', 'easyocr']

            for eng in engines_to_try:
                if eng == 'rapidocr':
                    try:
                        from rapidocr_onnxruntime import RapidOCR
                        logger.info("Initializing RapidOCR engine (ONNX Runtime)...")
                        self._ocr_engine = RapidOCR()
                        self._active_engine = 'rapidocr'
                        break
                    except Exception as e:
                        logger.warning(f"RapidOCR initialization failed: {e}")

                elif eng == 'paddleocr':
                    try:
                        from paddleocr import PaddleOCR
                        logger.info(f"Initializing PaddleOCR with lang={self.default_lang}")
                        self._ocr_engine = PaddleOCR(use_angle_cls=self.use_angle_cls, lang=self.default_lang)
                        self._active_engine = 'paddleocr'
                        break
                    except Exception as e:
                        logger.warning(f"PaddleOCR initialization failed: {e}")

                elif eng == 'easyocr':
                    try:
                        import easyocr
                        logger.info(f"Initializing EasyOCR with lang=[{self.default_lang}]")
                        self._ocr_engine = easyocr.Reader([self.default_lang])
                        self._active_engine = 'easyocr'
                        break
                    except Exception as e:
                        logger.warning(f"EasyOCR initialization failed: {e}")

            if self._ocr_engine is None:
                logger.error("No valid OCR engine (RapidOCR, PaddleOCR, EasyOCR) could be initialized.")
                raise RuntimeError("No OCR engine available. Install rapidocr_onnxruntime: pip install rapidocr_onnxruntime")

        return self._ocr_engine

    def extract_text(self, image_input: Union[str, np.ndarray]) -> Dict[str, Any]:
        """
        Extract text from an image (file path or numpy array / OpenCV image).

        :param image_input: Path to the image file or numpy array representation of the image.
        :return: Dictionary containing extracted text, lines detail, and status.
                 Format: {
                     "text": str,          # Full concatenated text
                     "details": list,       # List of {"text": str, "confidence": float, "bbox": list}
                     "success": bool
                 }
        """
        try:
            engine = self.ocr_engine  # Triggers lazy loading
            extracted_lines = []
            details = []

            if self._active_engine == 'rapidocr':
                result, _ = engine(image_input)
                if result:
                    for line in result:
                        bbox = line[0]
                        text_str = line[1]
                        confidence = float(line[2])

                        extracted_lines.append(text_str)
                        details.append({
                            "text": text_str,
                            "confidence": confidence,
                            "bbox": bbox
                        })

            elif self._active_engine == 'paddleocr':
                result = engine.ocr(image_input)
                if result and result[0] is not None:
                    for line in result[0]:
                        bbox = line[0]
                        text_str = line[1][0]
                        confidence = float(line[1][1])

                        extracted_lines.append(text_str)
                        details.append({
                            "text": text_str,
                            "confidence": confidence,
                            "bbox": bbox
                        })

            elif self._active_engine == 'easyocr':
                result = engine.readtext(image_input)
                if result:
                    for line in result:
                        bbox = [list(pt) for pt in line[0]]
                        text_str = line[1]
                        confidence = float(line[2])

                        extracted_lines.append(text_str)
                        details.append({
                            "text": text_str,
                            "confidence": confidence,
                            "bbox": bbox
                        })

            full_text = " ".join(extracted_lines)
            return {
                "text": full_text,
                "details": details,
                "success": True
            }

        except Exception as e:
            logger.error(f"Error during text extraction: {e}", exc_info=True)
            return {
                "text": "",
                "details": [],
                "success": False,
                "error": str(e)
            }

    def detect_language(self, text: str) -> Dict[str, Any]:
        """
        Detect the language of a given text string using langdetect.

        :param text: Text string to analyze.
        :return: Dictionary containing detected language code and success status.
                 Format: {"language": str, "success": bool}
        """
        if not text or not text.strip():
            return {
                "language": "unknown",
                "success": False,
                "error": "Input text is empty"
            }

        try:
            from langdetect import detect, detect_langs
            
            lang = detect(text)
            probabilities = detect_langs(text)
            
            prob_dict = {item.lang: item.prob for item in probabilities}

            return {
                "language": lang,
                "probabilities": prob_dict,
                "success": True
            }
        except ImportError:
            logger.error("langdetect is not installed. Please install it via `pip install langdetect`.")
            return {
                "language": "unknown",
                "success": False,
                "error": "langdetect library is missing. Install using: pip install langdetect"
            }
        except Exception as e:
            logger.error(f"Error during language detection: {e}", exc_info=True)
            return {
                "language": "unknown",
                "success": False,
                "error": str(e)
            }

    def process_image(self, image_input: Union[str, np.ndarray]) -> Dict[str, Any]:
        """
        Combined method to extract text from an image and detect its language.

        :param image_input: Path to image file or numpy image array.
        :return: Dictionary with extracted text, language, and details.
        """
        extraction_res = self.extract_text(image_input)
        if not extraction_res["success"] or not extraction_res["text"]:
            return {
                "text": extraction_res.get("text", ""),
                "details": extraction_res.get("details", []),
                "language": "unknown",
                "success": extraction_res["success"],
                "error": extraction_res.get("error", "No text extracted to perform language detection")
            }

        lang_res = self.detect_language(extraction_res["text"])

        return {
            "text": extraction_res["text"],
            "details": extraction_res["details"],
            "language": lang_res.get("language", "unknown"),
            "language_probabilities": lang_res.get("probabilities", {}),
            "success": True
        }


if __name__ == "__main__":
    # Quick test usage example
    logging.basicConfig(level=logging.INFO)
    processor = OCRProcessing(default_lang='en')
    print("OCRProcessing module initialized successfully.")
