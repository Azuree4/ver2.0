"""Run the trained YOLO11 segmentation model on Test_Images_Adr."""

import argparse
import csv
from pathlib import Path

from ultralytics import YOLO


ROOT = Path(__file__).resolve().parent
DEFAULT_SOURCE = ROOT / "Test_Images_Adr"
DEFAULT_WEIGHTS = ROOT / "runs" / "segment" / "yolo11n_custom" / "weights" / "best.pt"
DEFAULT_OUTPUT = ROOT / "runs" / "predict" / "Test_Images_Adr"
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}


def parse_args():
    parser = argparse.ArgumentParser(
        description="Predict and segment images using the trained YOLO11 model."
    )
    parser.add_argument("--source", type=Path, default=DEFAULT_SOURCE,
                        help=f"Folder of images (default: {DEFAULT_SOURCE})")
    parser.add_argument("--weights", type=Path, default=DEFAULT_WEIGHTS,
                        help=f"Trained model weights (default: {DEFAULT_WEIGHTS})")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT,
                        help=f"Output folder (default: {DEFAULT_OUTPUT})")
    parser.add_argument("--conf", type=float, default=0.25,
                        help="Minimum confidence threshold (default: 0.25)")
    parser.add_argument("--imgsz", type=int, default=640,
                        help="Inference image size (default: 640)")
    parser.add_argument("--device", default=None,
                        help="Inference device, e.g. 0 for NVIDIA GPU or cpu (default: automatic)")
    return parser.parse_args()


def main():
    args = parse_args()
    source = args.source.resolve()
    weights = args.weights.resolve()
    output = args.output.resolve()

    if not source.is_dir():
        raise FileNotFoundError(f"Image folder does not exist: {source}")
    if not weights.is_file():
        raise FileNotFoundError(f"Model weights not found: {weights}")

    image_files = sorted(
        path for path in source.iterdir()
        if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
    )
    if not image_files:
        raise FileNotFoundError(f"No supported images found in: {source}")

    print(f"Model: {weights}")
    print(f"Input: {source} ({len(image_files)} images)")
    print(f"Output: {output}")

    model = YOLO(str(weights), task="segment")
    prediction_options = {
        "source": [str(path) for path in image_files],
        "imgsz": args.imgsz,
        "conf": args.conf,
        "iou": 0.7,
        "save": True,
        "save_txt": True,
        "save_conf": True,
        "retina_masks": True,
        "project": str(output.parent),
        "name": output.name,
        "exist_ok": True,
        "verbose": False,
    }
    if args.device is not None:
        prediction_options["device"] = args.device

    results = model.predict(**prediction_options)
    report_path = output / "predictions.csv"
    total_detections = 0

    with report_path.open("w", newline="", encoding="utf-8-sig") as report_file:
        writer = csv.writer(report_file)
        writer.writerow(["image", "class_id", "class_name", "confidence",
                         "x1", "y1", "x2", "y2", "has_mask"])

        for result in results:
            boxes = result.boxes
            count = 0 if boxes is None else len(boxes)
            total_detections += count
            print(f"\n{Path(result.path).name}: {count} detection(s)")

            if boxes is None:
                continue
            xyxy = boxes.xyxy.cpu().tolist()
            classes = boxes.cls.cpu().tolist()
            confidences = boxes.conf.cpu().tolist()
            has_masks = result.masks is not None

            for box, class_id, confidence in zip(xyxy, classes, confidences):
                class_id = int(class_id)
                class_name = result.names.get(class_id, str(class_id))
                print(f"  {class_name}: {confidence:.3f}")
                writer.writerow([
                    Path(result.path).name, class_id, class_name, f"{confidence:.6f}",
                    *(f"{coordinate:.2f}" for coordinate in box), has_masks,
                ])

    print(f"\nFinished: {len(results)} images, {total_detections} detections")
    print(f"Annotated images and segmentation labels: {output}")
    print(f"Detection report: {report_path}")


if __name__ == "__main__":
    main()
