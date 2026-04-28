from __future__ import annotations

import argparse
from pathlib import Path

import torch
from PIL import Image, ImageDraw, ImageFont
from torchvision.models.detection import (
    fasterrcnn_mobilenet_v3_large_fpn,
    fasterrcnn_resnet50_fpn,
)
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor
from torchvision.transforms.functional import to_tensor


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Inferensi Faster R-CNN pada satu gambar.")
    parser.add_argument("--model", default="models/fasterrcnn_chili_best.pth")
    parser.add_argument("--image", required=True)
    parser.add_argument("--output", default="outputs/prediction.png")
    parser.add_argument("--threshold", type=float, default=0.5)
    return parser.parse_args()


def build_model(backbone: str, num_classes: int, min_size: int, max_size: int):
    if backbone == "mobilenet":
        model = fasterrcnn_mobilenet_v3_large_fpn(
            weights=None,
            weights_backbone=None,
            min_size=min_size,
            max_size=max_size,
        )
    else:
        model = fasterrcnn_resnet50_fpn(
            weights=None,
            weights_backbone=None,
            min_size=min_size,
            max_size=max_size,
        )

    in_features = model.roi_heads.box_predictor.cls_score.in_features
    model.roi_heads.box_predictor = FastRCNNPredictor(in_features, num_classes)
    return model


def draw_predictions(image: Image.Image, prediction: dict, label_to_class: dict[int, str], threshold: float):
    output = image.convert("RGB").copy()
    draw = ImageDraw.Draw(output)

    try:
        font = ImageFont.truetype("arial.ttf", 16)
    except OSError:
        font = ImageFont.load_default()

    rows = []
    for box, label, score in zip(
        prediction["boxes"].detach().cpu().tolist(),
        prediction["labels"].detach().cpu().tolist(),
        prediction["scores"].detach().cpu().tolist(),
    ):
        if float(score) < threshold:
            continue

        x1, y1, x2, y2 = box
        class_name = label_to_class.get(int(label), f"class_{label}")
        caption = f"{class_name} {float(score):.2f}"
        draw.rectangle((x1, y1, x2, y2), outline="#d11f1f", width=4)
        text_box = draw.textbbox((x1, y1), caption, font=font)
        text_width = text_box[2] - text_box[0]
        text_height = text_box[3] - text_box[1]
        y_text = max(0, y1 - text_height - 8)
        draw.rectangle((x1, y_text, x1 + text_width + 8, y_text + text_height + 8), fill="#d11f1f")
        draw.text((x1 + 4, y_text + 4), caption, fill="white", font=font)
        rows.append((class_name, float(score), [round(float(value), 2) for value in box]))

    return output, rows


def main() -> None:
    args = parse_args()
    model_path = Path(args.model)
    image_path = Path(args.image)
    output_path = Path(args.output)

    if not model_path.exists():
        raise FileNotFoundError(f"Model tidak ditemukan: {model_path}")
    if not image_path.exists():
        raise FileNotFoundError(f"Gambar tidak ditemukan: {image_path}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    checkpoint = torch.load(model_path, map_location=device)
    label_to_class = {int(key): value for key, value in checkpoint["label_to_class"].items()}

    model = build_model(
        backbone=checkpoint.get("backbone", "resnet50"),
        num_classes=len(label_to_class) + 1,
        min_size=int(checkpoint.get("min_size", 640)),
        max_size=int(checkpoint.get("max_size", 960)),
    )
    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(device)
    model.eval()

    image = Image.open(image_path).convert("RGB")
    with torch.no_grad():
        prediction = model([to_tensor(image).to(device)])[0]

    output_image, rows = draw_predictions(image, prediction, label_to_class, args.threshold)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_image.save(output_path)

    print(f"Hasil disimpan: {output_path}")
    if rows:
        for class_name, score, box in rows:
            print(f"{class_name}\t{score:.4f}\t{box}")
    else:
        print("Tidak ada deteksi di atas threshold.")


if __name__ == "__main__":
    main()
