from __future__ import annotations

import argparse
import json
import math
import random
import time
from collections import defaultdict
from pathlib import Path

import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset, Subset
from torchvision.models.detection import (
    FasterRCNN_MobileNet_V3_Large_FPN_Weights,
    FasterRCNN_ResNet50_FPN_Weights,
    fasterrcnn_mobilenet_v3_large_fpn,
    fasterrcnn_resnet50_fpn,
)
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor
from torchvision.transforms import functional as F


EXPECTED_SEVERITY_CLASSES = [
    "anthracnose_mild",
    "anthracnose_moderate",
    "anthracnose_severe",
    "leaf_spot_mild",
    "leaf_spot_moderate",
    "leaf_spot_severe",
    "yellow_virus_mild",
    "yellow_virus_moderate",
    "yellow_virus_severe",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Training Faster R-CNN untuk dataset cabai format COCO."
    )
    parser.add_argument("--data-dir", default="train", help="Folder dataset COCO.")
    parser.add_argument(
        "--annotation-file",
        default="_annotations.coco.json",
        help="Nama file anotasi di dalam data-dir.",
    )
    parser.add_argument("--output-dir", default="models", help="Folder output model.")
    parser.add_argument(
        "--backbone",
        choices=["resnet50", "mobilenet"],
        default="resnet50",
        help="Backbone Faster R-CNN.",
    )
    parser.add_argument(
        "--pretrained",
        action="store_true",
        help="Gunakan bobot COCO pretrained. Akan download bobot jika belum ada.",
    )
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--lr", type=float, default=0.005)
    parser.add_argument("--momentum", type=float, default=0.9)
    parser.add_argument("--weight-decay", type=float, default=0.0005)
    parser.add_argument("--val-split", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--min-size", type=int, default=640)
    parser.add_argument("--max-size", type=int, default=960)
    parser.add_argument("--log-every", type=int, default=20)
    parser.add_argument("--max-train-samples", type=int, default=None)
    parser.add_argument("--max-val-samples", type=int, default=None)
    parser.add_argument(
        "--check-data-only",
        action="store_true",
        help="Hanya cek dataset, tidak menjalankan training.",
    )
    return parser.parse_args()


class ChiliCocoDataset(Dataset):
    def __init__(
        self,
        data_dir: str | Path,
        annotation_file: str = "_annotations.coco.json",
        train: bool = True,
    ) -> None:
        self.data_dir = Path(data_dir)
        self.annotation_path = self.data_dir / annotation_file
        self.train = train

        if not self.annotation_path.exists():
            raise FileNotFoundError(f"Anotasi tidak ditemukan: {self.annotation_path}")

        with self.annotation_path.open("r", encoding="utf-8") as file:
            coco = json.load(file)

        self.images_by_id = {image["id"]: image for image in coco["images"]}
        self.categories_by_id = {category["id"]: category for category in coco["categories"]}
        self.annotations_by_image: dict[int, list[dict]] = defaultdict(list)

        valid_category_ids = set()
        for annotation in coco["annotations"]:
            x, y, width, height = annotation["bbox"]
            width = float(width)
            height = float(height)
            if width <= 0 or height <= 0:
                continue
            self.annotations_by_image[annotation["image_id"]].append(annotation)
            valid_category_ids.add(annotation["category_id"])

        self.original_category_ids = sorted(valid_category_ids)
        self.category_id_to_label = {
            category_id: index + 1 for index, category_id in enumerate(self.original_category_ids)
        }
        self.label_to_class = {
            self.category_id_to_label[category_id]: self.categories_by_id[category_id]["name"]
            for category_id in self.original_category_ids
        }
        self.class_to_label = {name: label for label, name in self.label_to_class.items()}

        self.image_ids = []
        for image_id, image_info in self.images_by_id.items():
            image_path = self.data_dir / image_info["file_name"]
            if image_path.exists() and self.annotations_by_image.get(image_id):
                self.image_ids.append(image_id)

        self.image_ids.sort()

    def __len__(self) -> int:
        return len(self.image_ids)

    def __getitem__(self, index: int):
        image_id = self.image_ids[index]
        image_info = self.images_by_id[image_id]
        image_path = self.data_dir / image_info["file_name"]

        image = Image.open(image_path).convert("RGB")
        image_width, image_height = image.size

        boxes = []
        labels = []
        for annotation in self.annotations_by_image[image_id]:
            x, y, width, height = annotation["bbox"]
            x = float(x)
            y = float(y)
            width = float(width)
            height = float(height)
            x1 = max(0.0, float(x))
            y1 = max(0.0, float(y))
            x2 = min(float(image_width), float(x + width))
            y2 = min(float(image_height), float(y + height))

            if x2 <= x1 or y2 <= y1:
                continue

            boxes.append([x1, y1, x2, y2])
            labels.append(self.category_id_to_label[annotation["category_id"]])

        boxes_tensor = torch.as_tensor(boxes, dtype=torch.float32)
        labels_tensor = torch.as_tensor(labels, dtype=torch.int64)
        image_tensor = F.to_tensor(image)

        if self.train and random.random() < 0.5:
            image_tensor = F.hflip(image_tensor)
            boxes_tensor[:, [0, 2]] = image_width - boxes_tensor[:, [2, 0]]

        area = (boxes_tensor[:, 2] - boxes_tensor[:, 0]) * (
            boxes_tensor[:, 3] - boxes_tensor[:, 1]
        )
        iscrowd = torch.zeros((boxes_tensor.shape[0],), dtype=torch.int64)

        target = {
            "boxes": boxes_tensor,
            "labels": labels_tensor,
            "image_id": torch.tensor([image_id], dtype=torch.int64),
            "area": area,
            "iscrowd": iscrowd,
        }
        return image_tensor, target

    @property
    def num_classes_with_background(self) -> int:
        return len(self.label_to_class) + 1

    def summary(self) -> dict:
        annotation_count_by_label = defaultdict(int)
        for annotations in self.annotations_by_image.values():
            for annotation in annotations:
                label = self.category_id_to_label.get(annotation["category_id"])
                if label is not None:
                    annotation_count_by_label[label] += 1

        return {
            "images": len(self.image_ids),
            "annotations": sum(annotation_count_by_label.values()),
            "classes": [
                {
                    "label": label,
                    "class_name": self.label_to_class[label],
                    "annotations": annotation_count_by_label[label],
                }
                for label in sorted(self.label_to_class)
            ],
        }


def collate_fn(batch):
    return tuple(zip(*batch))


def make_model(
    num_classes: int,
    backbone: str,
    pretrained: bool,
    min_size: int,
    max_size: int,
):
    if backbone == "mobilenet":
        weights = FasterRCNN_MobileNet_V3_Large_FPN_Weights.DEFAULT if pretrained else None
        model = fasterrcnn_mobilenet_v3_large_fpn(
            weights=weights,
            weights_backbone=None,
            min_size=min_size,
            max_size=max_size,
        )
    else:
        weights = FasterRCNN_ResNet50_FPN_Weights.DEFAULT if pretrained else None
        model = fasterrcnn_resnet50_fpn(
            weights=weights,
            weights_backbone=None,
            min_size=min_size,
            max_size=max_size,
        )

    in_features = model.roi_heads.box_predictor.cls_score.in_features
    model.roi_heads.box_predictor = FastRCNNPredictor(in_features, num_classes)
    return model


def split_dataset(
    dataset: ChiliCocoDataset,
    val_split: float,
    seed: int,
    max_train_samples: int | None,
    max_val_samples: int | None,
) -> tuple[Subset, Subset]:
    indices = list(range(len(dataset)))
    rng = random.Random(seed)
    rng.shuffle(indices)

    val_count = int(len(indices) * val_split)
    if len(indices) > 1:
        val_count = max(1, val_count)
    val_count = min(val_count, len(indices) - 1)

    val_indices = indices[:val_count]
    train_indices = indices[val_count:]

    if max_train_samples is not None:
        train_indices = train_indices[:max_train_samples]
    if max_val_samples is not None:
        val_indices = val_indices[:max_val_samples]

    return Subset(dataset, train_indices), Subset(dataset, val_indices)


def move_targets_to_device(targets, device):
    return [{key: value.to(device) for key, value in target.items()} for target in targets]


def train_one_epoch(model, loader, optimizer, device, epoch: int, log_every: int) -> float:
    model.train()
    running_loss = 0.0
    batch_count = 0
    start_time = time.time()

    for batch_index, (images, targets) in enumerate(loader, start=1):
        images = [image.to(device) for image in images]
        targets = move_targets_to_device(targets, device)

        loss_dict = model(images, targets)
        losses = sum(loss for loss in loss_dict.values())
        loss_value = float(losses.item())

        if not math.isfinite(loss_value):
            raise RuntimeError(f"Loss tidak valid: {loss_value}")

        optimizer.zero_grad(set_to_none=True)
        losses.backward()
        optimizer.step()

        running_loss += loss_value
        batch_count += 1

        if batch_index % log_every == 0 or batch_index == len(loader):
            elapsed = time.time() - start_time
            print(
                f"epoch={epoch} batch={batch_index}/{len(loader)} "
                f"loss={loss_value:.4f} avg_loss={running_loss / batch_count:.4f} "
                f"time={elapsed:.1f}s",
                flush=True,
            )

    return running_loss / max(1, batch_count)


@torch.no_grad()
def evaluate_loss(model, loader, device) -> float:
    previous_state = model.training
    model.train()
    running_loss = 0.0
    batch_count = 0

    for images, targets in loader:
        images = [image.to(device) for image in images]
        targets = move_targets_to_device(targets, device)

        loss_dict = model(images, targets)
        losses = sum(loss for loss in loss_dict.values())
        running_loss += float(losses.item())
        batch_count += 1

    model.train(previous_state)
    return running_loss / max(1, batch_count)


def save_checkpoint(
    output_path: Path,
    model,
    dataset: ChiliCocoDataset,
    epoch: int,
    train_loss: float,
    val_loss: float,
    args: argparse.Namespace,
) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    checkpoint = {
        "model_state_dict": model.state_dict(),
        "epoch": epoch,
        "train_loss": train_loss,
        "val_loss": val_loss,
        "backbone": args.backbone,
        "min_size": args.min_size,
        "max_size": args.max_size,
        "label_to_class": {str(key): value for key, value in dataset.label_to_class.items()},
        "class_to_label": dataset.class_to_label,
    }
    torch.save(checkpoint, output_path)


def write_class_mapping(output_dir: Path, dataset: ChiliCocoDataset) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    mapping_path = output_dir / "class_mapping.json"
    payload = {
        "background_label": 0,
        "label_to_class": {str(key): value for key, value in dataset.label_to_class.items()},
        "class_to_label": dataset.class_to_label,
    }
    mapping_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def write_training_history(output_dir: Path, history: list[dict]) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    history_path = output_dir / "training_history.json"
    history_path.write_text(json.dumps(history, indent=2), encoding="utf-8")


def print_dataset_report(dataset: ChiliCocoDataset) -> None:
    summary = dataset.summary()
    actual_classes = [item["class_name"] for item in summary["classes"]]

    print("=" * 72)
    print("DATASET REPORT")
    print("=" * 72)
    print(f"Annotation file : {dataset.annotation_path}")
    print(f"Images          : {summary['images']}")
    print(f"Annotations     : {summary['annotations']}")
    print(f"Classes used    : {len(actual_classes)}")
    print()
    for item in summary["classes"]:
        print(
            f"label={item['label']:>2} | {item['class_name']:<30} | "
            f"annotations={item['annotations']}"
        )

    if sorted(actual_classes) != sorted(EXPECTED_SEVERITY_CLASSES):
        print()
        print("PERINGATAN:")
        print("Kelas pada dataset ini belum sama dengan 9 kelas severity skripsi.")
        print("Training tetap bisa berjalan memakai kelas aktual di JSON.")
    print()


def main() -> None:
    args = parse_args()
    random.seed(args.seed)
    torch.manual_seed(args.seed)

    data_dir = Path(args.data_dir)
    dataset = ChiliCocoDataset(data_dir, args.annotation_file, train=True)
    print_dataset_report(dataset)

    output_dir = Path(args.output_dir)
    write_class_mapping(output_dir, dataset)

    if args.check_data_only:
        print("Cek dataset selesai. Training tidak dijalankan karena --check-data-only aktif.")
        return

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")
    if device.type == "cpu":
        print("Catatan: training Faster R-CNN di CPU akan cukup lama.")

    train_subset, val_subset = split_dataset(
        dataset=dataset,
        val_split=args.val_split,
        seed=args.seed,
        max_train_samples=args.max_train_samples,
        max_val_samples=args.max_val_samples,
    )

    print(f"Train images: {len(train_subset)}")
    print(f"Valid images: {len(val_subset)}")
    print()

    train_loader = DataLoader(
        train_subset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.workers,
        collate_fn=collate_fn,
    )
    val_loader = DataLoader(
        val_subset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.workers,
        collate_fn=collate_fn,
    )

    model = make_model(
        num_classes=dataset.num_classes_with_background,
        backbone=args.backbone,
        pretrained=args.pretrained,
        min_size=args.min_size,
        max_size=args.max_size,
    )
    model.to(device)

    params = [parameter for parameter in model.parameters() if parameter.requires_grad]
    optimizer = torch.optim.SGD(
        params,
        lr=args.lr,
        momentum=args.momentum,
        weight_decay=args.weight_decay,
    )
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=3, gamma=0.1)

    best_val_loss = float("inf")
    best_path = output_dir / "fasterrcnn_chili_best.pth"
    last_path = output_dir / "fasterrcnn_chili_last.pth"
    history = []

    for epoch in range(1, args.epochs + 1):
        train_loss = train_one_epoch(
            model=model,
            loader=train_loader,
            optimizer=optimizer,
            device=device,
            epoch=epoch,
            log_every=args.log_every,
        )
        val_loss = evaluate_loss(model, val_loader, device) if len(val_subset) else float("nan")
        scheduler.step()

        print(
            f"epoch={epoch} selesai | train_loss={train_loss:.4f} | "
            f"val_loss={val_loss:.4f}",
            flush=True,
        )
        history.append(
            {
                "epoch": epoch,
                "train_loss": train_loss,
                "val_loss": val_loss,
                "lr": optimizer.param_groups[0]["lr"],
            }
        )
        write_training_history(output_dir, history)

        save_checkpoint(last_path, model, dataset, epoch, train_loss, val_loss, args)
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            save_checkpoint(best_path, model, dataset, epoch, train_loss, val_loss, args)
            print(f"Model terbaik disimpan: {best_path}")

    print()
    print("Training selesai.")
    print(f"Model terakhir : {last_path.resolve()}")
    print(f"Model terbaik  : {best_path.resolve()}")
    print(f"Mapping kelas  : {(output_dir / 'class_mapping.json').resolve()}")


if __name__ == "__main__":
    main()
