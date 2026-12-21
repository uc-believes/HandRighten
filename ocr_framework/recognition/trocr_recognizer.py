"""Microsoft TrOCR recognition engine implementation."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np

try:
    import torch
    from transformers import (
        AutoImageProcessor,
        RobertaTokenizer,
        TrOCRProcessor,
        VisionEncoderDecoderModel,
    )
    TROCR_AVAILABLE = True
except ImportError:
    TROCR_AVAILABLE = False

from ocr_framework.exceptions import RecognitionError
from ocr_framework.models.bbox import BoundingBox, Point, Polygon
from ocr_framework.models.image import ImagePayload
from ocr_framework.models.ocr_result import DetectionRegion, OCRLine
from ocr_framework.recognition.base import TextRecognizer
from ocr_framework.utils.gpu import resolve_use_gpu

if TYPE_CHECKING:
    from ocr_framework.pipeline.context import PipelineContext


class TrOCRRecognizer(TextRecognizer):
    """Microsoft TrOCR text recognizer for handwritten and printed text.

    TrOCR is a transformer-based OCR model that excels at handwriting
    recognition while also supporting printed text. It uses an
    encoder-decoder architecture similar to machine translation models.
    """

    def __init__(
        self,
        model_name: str = "microsoft/trocr-base-handwritten",
        use_gpu: bool = False,
    ) -> None:
        """Initialize the TrOCR recognizer.

        Args:
            model_name: HuggingFace model name. Options include:
                - 'microsoft/trocr-base-handwritten' (default)
                - 'microsoft/trocr-small-handwritten'
                - 'microsoft/trocr-base-printed'
            use_gpu: Whether to use GPU acceleration.

        Raises:
            ImportError: If transformers library is not installed.
        """
        if not TROCR_AVAILABLE:
            raise ImportError(
                "transformers library is not installed. Install it with: "
                "pip install transformers torch"
            )

        self._model_name = model_name
        self._use_gpu = use_gpu
        self._processor: TrOCRProcessor | None = None
        self._model: VisionEncoderDecoderModel | None = None

    @property
    def name(self) -> str:
        """Return the recognizer identifier."""
        return "trocr_recognizer"

    def _get_model(self) -> tuple[TrOCRProcessor, VisionEncoderDecoderModel]:
        """Lazy-load the TrOCR model and processor.

        Returns:
            Tuple of (processor, model).

        Raises:
            RecognitionError: If model loading fails.
        """
        if self._processor is None or self._model is None:
            try:
                device = "cuda" if resolve_use_gpu(self._use_gpu) else "cpu"
                try:
                    self._processor = TrOCRProcessor.from_pretrained(self._model_name)
                except Exception:
                    image_processor = AutoImageProcessor.from_pretrained(self._model_name)
                    tokenizer = RobertaTokenizer.from_pretrained(self._model_name)
                    self._processor = TrOCRProcessor(
                        image_processor=image_processor,
                        tokenizer=tokenizer,
                    )
                self._model = VisionEncoderDecoderModel.from_pretrained(self._model_name).to(device)
                self._model.eval()
            except Exception as exc:
                raise RecognitionError(f"Failed to load TrOCR model: {exc}") from exc

        return self._processor, self._model

    @staticmethod
    def _bbox_bounds(bbox: BoundingBox | Polygon) -> tuple[float, float, float, float]:
        """Extract axis-aligned bounds (x_min, y_min, x_max, y_max) from a bbox."""
        if hasattr(bbox, "x_min"):
            return float(bbox.x_min), float(bbox.y_min), float(bbox.x_max), float(bbox.y_max)
        xs = [p.x for p in bbox.points]
        ys = [p.y for p in bbox.points]
        return float(min(xs)), float(min(ys)), float(max(xs)), float(max(ys))

    def _generate_text(
        self,
        processor: TrOCRProcessor,
        model: VisionEncoderDecoderModel,
        pil_image: Any,
    ) -> str:
        """Run TrOCR generation on a single PIL image."""
        pixel_values = processor(pil_image, return_tensors="pt").pixel_values.to(model.device)
        with torch.no_grad():
            generated_ids = model.generate(pixel_values, max_new_tokens=128)
        return processor.batch_decode(generated_ids, skip_special_tokens=True)[0].strip()

    def recognize(
        self,
        image: ImagePayload,
        regions: list[DetectionRegion],
        context: PipelineContext,
    ) -> list[OCRLine]:
        """Recognize text from detected regions.

        Args:
            image: Input image payload.
            regions: Detection regions to transcribe.
            context: Pipeline execution context.

        Returns:
            Recognized OCR lines.

        Raises:
            RecognitionError: If recognition fails.
        """
        try:
            processor, model = self._get_model()

            # Convert image to PIL format
            pil_image = self._convert_to_pil(image)
            width, height = pil_image.size

            if not regions:
                text = self._generate_text(processor, model, pil_image)
                if not text:
                    return []
                return [
                    OCRLine(
                        text=text,
                        confidence=1.0,  # TrOCR doesn't provide calibrated confidence scores
                        bbox=BoundingBox(
                            x_min=0.0,
                            y_min=0.0,
                            x_max=float(image.width),
                            y_max=float(image.height),
                        ),
                        engine_name=self.name,
                        language=context.config.language,
                    )
                ]

            sorted_regions = sorted(
                regions,
                key=lambda r: (self._bbox_bounds(r.bbox)[1], self._bbox_bounds(r.bbox)[0]),
            )

            lines: list[OCRLine] = []
            for reg in sorted_regions:
                x_min_raw, y_min_raw, x_max_raw, y_max_raw = self._bbox_bounds(reg.bbox)
                box_h = max(1.0, y_max_raw - y_min_raw)
                pad_x = max(6, int(box_h * 0.10))
                pad_y = max(4, int(box_h * 0.08))
                x_min = max(0, int(x_min_raw) - pad_x)
                y_min = max(0, int(y_min_raw) - pad_y)
                x_max = min(width, int(x_max_raw) + pad_x)
                y_max = min(height, int(y_max_raw) + pad_y)

                if x_max - x_min < 5 or y_max - y_min < 5:
                    continue

                crop = pil_image.crop((x_min, y_min, x_max, y_max))
                text = self._generate_text(processor, model, crop)
                if text:
                    lines.append(
                        OCRLine(
                            text=text,
                            confidence=1.0,  # TrOCR doesn't provide calibrated confidence scores
                            bbox=reg.bbox,
                            engine_name=self.name,
                            language=context.config.language,
                        )
                    )

            return lines

        except Exception as exc:
            raise RecognitionError(f"TrOCR recognition failed: {exc}") from exc

    def _convert_to_pil(self, image: ImagePayload) -> Any:
        """Convert ImagePayload to PIL Image.

        Args:
            image: Input image payload.

        Returns:
            PIL Image object.

        Raises:
            RecognitionError: If conversion fails.
        """
        try:
            from PIL import Image as PILImage

            # Convert BGR to RGB if needed
            if image.color_space.value == "BGR":
                import cv2
                rgb_data = cv2.cvtColor(image.data, cv2.COLOR_BGR2RGB)
            else:
                rgb_data = image.data

            # Convert to PIL Image
            pil_image = PILImage.fromarray(rgb_data)
            return pil_image

        except ImportError:
            raise RecognitionError("PIL library is not installed")
        except Exception as exc:
            raise RecognitionError(f"Failed to convert image to PIL format: {exc}") from exc
