"""Test script for Handwriting OCR using PaddleOCR Line Detection + Microsoft TrOCR."""

import argparse
import os
from pathlib import Path

os.environ.setdefault("PADDLE_PDX_ENABLE_MKLDNN_BYDEFAULT", "0")

import cv2
import torch
from PIL import Image
from transformers import AutoImageProcessor, RobertaTokenizer, TrOCRProcessor, VisionEncoderDecoderModel
from ocr_framework.detection.paddle_detector import PaddleDetector
from ocr_framework.loaders.image_loader import ImageLoader
from ocr_framework.pipeline.context import PipelineContext
from ocr_framework.config.schema import FrameworkConfig


def get_bbox_coords(bbox):
    if hasattr(bbox, "x_min"):
        return bbox.x_min, bbox.y_min, bbox.x_max, bbox.y_max
    if hasattr(bbox, "points"):
        xs = [p.x for p in bbox.points]
        ys = [p.y for p in bbox.points]
        return min(xs), min(ys), max(xs), max(ys)
    return 0, 0, 0, 0


def main():
    parser = argparse.ArgumentParser(description="Handwriting OCR using PaddleOCR Detector + Microsoft TrOCR")
    parser.add_argument("--image", type=str, required=True, help="Path to input handwritten image")
    parser.add_argument("--gpu", action="store_true", help="Use GPU acceleration if available")
    args = parser.parse_args()

    image_path = args.image
    if not os.path.exists(image_path):
        print(f"Error: Image not found at {image_path}")
        return

    print("=" * 60)
    print("Handwriting OCR: PaddleOCR Detector + Microsoft TrOCR Recognizer")
    print("=" * 60)
    print(f"Input image: {image_path}")

    # 1. Detect Lines with Framework's PaddleDetector
    print("\n[1/3] Detecting handwritten lines with PaddleDetector...")
    detector = PaddleDetector(lang="en", use_gpu=args.gpu)
    doc = ImageLoader().load(Path(image_path))
    image_payload = doc.pages[0].image
    context = PipelineContext(input_path=Path(image_path), config=FrameworkConfig())

    regions = detector.detect(image_payload, context)
    if not regions:
        print("No text regions detected.")
        return

    # Sort detected regions top to bottom
    regions = sorted(regions, key=lambda r: (get_bbox_coords(r.bbox)[1], get_bbox_coords(r.bbox)[0]))
    print(f" -> Successfully detected {len(regions)} text lines.")

    # 2. Load TrOCR Model & Processor
    print("\n[2/3] Loading Microsoft TrOCR (microsoft/trocr-base-handwritten)...")
    device = "cuda" if (args.gpu and torch.cuda.is_available()) else "cpu"
    print(f" -> Running on device: {device.upper()}")

    feature_extractor = AutoImageProcessor.from_pretrained("microsoft/trocr-base-handwritten")
    tokenizer = RobertaTokenizer.from_pretrained("microsoft/trocr-base-handwritten")
    processor = TrOCRProcessor(image_processor=feature_extractor, tokenizer=tokenizer)
    model = VisionEncoderDecoderModel.from_pretrained("microsoft/trocr-base-handwritten").to(device)
    model.eval()

    # 3. Read image with OpenCV for cropping
    img_bgr = cv2.imread(image_path)
    if img_bgr is None:
        print(f"Error: Failed to decode image at {image_path}")
        return
    height, width = img_bgr.shape[:2]

    print("\n" + "=" * 60)
    print("EXTRACTING HANDWRITTEN LINES (TrOCR)")
    print("=" * 60)

    extracted_lines = []
    for idx, reg in enumerate(regions, 1):
        x_min_raw, y_min_raw, x_max_raw, y_max_raw = get_bbox_coords(reg.bbox)
        box_h = max(1.0, float(y_max_raw) - float(y_min_raw))
        pad_x = max(6, int(box_h * 0.10))
        pad_y = max(4, int(box_h * 0.08))
        x_min = max(0, int(x_min_raw) - pad_x)
        x_max = min(width, int(x_max_raw) + pad_x)
        y_min = max(0, int(y_min_raw) - pad_y)
        y_max = min(height, int(y_max_raw) + pad_y)

        line_crop = img_bgr[y_min:y_max, x_min:x_max]
        if line_crop.size == 0 or line_crop.shape[0] < 5 or line_crop.shape[1] < 5:
            continue

        pil_line = Image.fromarray(cv2.cvtColor(line_crop, cv2.COLOR_BGR2RGB))

        # Generate text with TrOCR (explicit max_new_tokens avoids default max_length=21 truncation)
        pixel_values = processor(pil_line, return_tensors="pt").pixel_values.to(device)
        with torch.no_grad():
            generated_ids = model.generate(pixel_values, max_new_tokens=128)
        line_text = processor.batch_decode(generated_ids, skip_special_tokens=True)[0].strip()

        if line_text:
            extracted_lines.append(line_text)
            print(f"Line {idx:02d}: {line_text}", flush=True)

    print("\n" + "=" * 60)
    print("FINAL TRANSCRIBED HANDWRITTEN DOCUMENT:")
    print("=" * 60)
    print("\n".join(extracted_lines))
    print("=" * 60)


if __name__ == "__main__":
    main()
