from __future__ import annotations

import json
import os
import random
import subprocess
import sys
from collections import defaultdict
from pathlib import Path

import matplotlib.patches as patches
import matplotlib.pyplot as plt
import streamlit as st
import torch
from PIL import Image, ImageDraw, ImageFont
from torchvision.models.detection import (
    fasterrcnn_mobilenet_v3_large_fpn,
    fasterrcnn_resnet50_fpn,
)
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor
from torchvision.transforms.functional import to_tensor


ROOT_DIR = Path(__file__).resolve().parent
DEFAULT_DATA_DIR = ROOT_DIR / "train"
DEFAULT_OUTPUT_DIR = ROOT_DIR / "models"
DEFAULT_MODEL_PATH = DEFAULT_OUTPUT_DIR / "fasterrcnn_chili_best.pth"
DEFAULT_LOG_PATH = ROOT_DIR / "outputs" / "training.log"

HEALTHY_CLASSES = {"cabai sehat", "dauncabai sehat"}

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


st.set_page_config(page_title="Deteksi Penyakit Cabai", layout="wide")

st.markdown(
    """
    <style>
    .block-container { padding-top: 1.25rem; padding-bottom: 2rem; }
    .small-note { color: #4b5563; font-size: 0.92rem; }
    .ok-box {
        border-left: 4px solid #16834a;
        background: #f3faf6;
        padding: 0.65rem 0.85rem;
    }
    .warn-box {
        border-left: 4px solid #b7791f;
        background: #fffaf0;
        padding: 0.65rem 0.85rem;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


def load_coco_json(data_dir: Path) -> dict:
    annotation_path = data_dir / "_annotations.coco.json"
    if not annotation_path.exists():
        raise FileNotFoundError(f"File anotasi tidak ditemukan: {annotation_path}")
    return json.loads(annotation_path.read_text(encoding="utf-8"))


def valid_annotations(coco: dict) -> list[dict]:
    output = []
    for annotation in coco.get("annotations", []):
        x, y, width, height = annotation["bbox"]
        if float(width) > 0 and float(height) > 0:
            output.append(annotation)
    return output


def training_category_map(coco: dict) -> dict[int, int]:
    category_ids = sorted({annotation["category_id"] for annotation in valid_annotations(coco)})
    return {category_id: index + 1 for index, category_id in enumerate(category_ids)}


def dataset_summary(data_dir: Path) -> dict:
    coco = load_coco_json(data_dir)
    categories = {category["id"]: category["name"] for category in coco.get("categories", [])}
    annotations = valid_annotations(coco)
    counts = defaultdict(int)
    used_image_ids = set()

    existing_images = 0
    for image_info in coco.get("images", []):
        if (data_dir / image_info["file_name"]).exists():
            existing_images += 1

    for annotation in annotations:
        category_id = annotation["category_id"]
        counts[category_id] += 1
        used_image_ids.add(annotation["image_id"])

    category_to_label = training_category_map(coco)
    rows = []
    for category_id in sorted(counts):
        rows.append(
            {
                "label_training": category_to_label[category_id],
                "category_id_coco": category_id,
                "kelas": categories.get(category_id, f"category_{category_id}"),
                "jumlah_bbox": counts[category_id],
            }
        )

    return {
        "images": len(coco.get("images", [])),
        "existing_images": existing_images,
        "images_with_annotations": len(used_image_ids),
        "annotations": len(annotations),
        "categories": categories,
        "category_to_label": category_to_label,
        "rows": rows,
        "coco": coco,
    }


def annotations_by_image(coco: dict) -> dict[int, list[dict]]:
    grouped = defaultdict(list)
    for annotation in valid_annotations(coco):
        grouped[annotation["image_id"]].append(annotation)
    return grouped


def find_image_path(data_dir: Path, file_name: str) -> Path:
    image_path = data_dir / file_name
    if image_path.exists():
        return image_path

    matches = sorted(data_dir.rglob(Path(file_name).name))
    if matches:
        return matches[0]

    raise FileNotFoundError(f"Gambar tidak ditemukan: {file_name}")


def folder_tree(root_dir: Path, max_files: int = 80) -> str:
    lines = [str(root_dir)]
    if not root_dir.exists():
        return "\n".join(lines)

    files = sorted(root_dir.iterdir(), key=lambda path: (path.is_file(), path.name.lower()))
    for child in files[:max_files]:
        lines.append(f"|-- {child.name}")
    if len(files) > max_files:
        lines.append(f"|-- ... {len(files) - max_files} item lain")
    return "\n".join(lines)


def make_visualization(data_dir: Path, sample_count: int, seed: int):
    summary = dataset_summary(data_dir)
    coco = summary["coco"]
    categories = summary["categories"]
    grouped = annotations_by_image(coco)

    image_infos = [image_info for image_info in coco["images"] if grouped.get(image_info["id"])]
    random.seed(seed)
    selected = random.sample(image_infos, min(sample_count, len(image_infos)))

    fig, axes = plt.subplots(len(selected), 1, figsize=(13, max(4, 4.6 * len(selected))))
    if len(selected) == 1:
        axes = [axes]

    for ax, image_info in zip(axes, selected):
        image_path = find_image_path(data_dir, image_info["file_name"])
        image = Image.open(image_path).convert("RGB")

        ax.imshow(image)
        ax.axis("off")
        ax.set_title(image_info["file_name"], fontsize=11)

        for annotation in grouped[image_info["id"]]:
            x, y, width, height = [float(value) for value in annotation["bbox"]]
            label = categories.get(annotation["category_id"], str(annotation["category_id"]))
            rect = patches.Rectangle(
                (x, y),
                width,
                height,
                linewidth=2,
                edgecolor="#d11f1f",
                facecolor="none",
            )
            ax.add_patch(rect)
            ax.text(
                x,
                max(0, y - 5),
                label,
                fontsize=9,
                color="white",
                bbox={"facecolor": "#d11f1f", "edgecolor": "none", "alpha": 0.88, "pad": 2},
            )

    plt.tight_layout()
    return fig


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


@st.cache_resource(show_spinner=False)
def load_detector(model_path: str, device_name: str):
    device = torch.device(device_name)
    checkpoint = torch.load(model_path, map_location=device)
    label_to_class = {int(key): value for key, value in checkpoint["label_to_class"].items()}
    backbone = checkpoint.get("backbone", "resnet50")
    min_size = int(checkpoint.get("min_size", 640))
    max_size = int(checkpoint.get("max_size", 960))

    model = build_model(
        backbone=backbone,
        num_classes=len(label_to_class) + 1,
        min_size=min_size,
        max_size=max_size,
    )
    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(device)
    model.eval()
    return model, label_to_class


def draw_predictions(
    image: Image.Image,
    prediction: dict,
    label_to_class: dict[int, str],
    threshold: float,
) -> tuple[Image.Image, list[dict]]:
    output = image.convert("RGB").copy()
    draw = ImageDraw.Draw(output)

    try:
        font = ImageFont.truetype("arial.ttf", 16)
    except OSError:
        font = ImageFont.load_default()

    boxes = prediction["boxes"].detach().cpu().tolist()
    labels = prediction["labels"].detach().cpu().tolist()
    scores = prediction["scores"].detach().cpu().tolist()

    rows = []
    for box, label, score in zip(boxes, labels, scores):
        if score < threshold:
            continue

        x1, y1, x2, y2 = box
        class_name = label_to_class.get(label, f"class_{label}")
        caption = f"{class_name} {score:.2f}"

        draw.rectangle((x1, y1, x2, y2), outline="#d11f1f", width=4)
        text_box = draw.textbbox((x1, y1), caption, font=font)
        text_width = text_box[2] - text_box[0]
        text_height = text_box[3] - text_box[1]
        y_text = max(0, y1 - text_height - 8)
        draw.rectangle((x1, y_text, x1 + text_width + 8, y_text + text_height + 8), fill="#d11f1f")
        draw.text((x1 + 4, y_text + 4), caption, fill="white", font=font)
        rows.append({"kelas": class_name, "confidence": round(float(score), 4)})

    return output, rows


def infer_health_from_detections(rows: list[dict]) -> dict:
    sick_rows = [
        row for row in rows if row["kelas"].strip().lower() not in HEALTHY_CLASSES
    ]
    healthy_rows = [
        row for row in rows if row["kelas"].strip().lower() in HEALTHY_CLASSES
    ]

    if sick_rows:
        confidence = max(row["confidence"] for row in sick_rows)
        dominant = max(sick_rows, key=lambda row: row["confidence"])
        return {
            "status": "Sakit",
            "confidence": confidence,
            "reason": f"Terdeteksi kelas penyakit: {dominant['kelas']}",
        }

    if healthy_rows:
        confidence = max(row["confidence"] for row in healthy_rows)
        dominant = max(healthy_rows, key=lambda row: row["confidence"])
        return {
            "status": "Sehat",
            "confidence": confidence,
            "reason": f"Hanya terdeteksi kelas sehat: {dominant['kelas']}",
        }

    return {
        "status": "Tidak yakin",
        "confidence": 0.0,
        "reason": "Tidak ada objek yang terdeteksi di atas threshold.",
    }


def box_iou(box_a: list[float], box_b: list[float]) -> float:
    ax1, ay1, ax2, ay2 = box_a
    bx1, by1, bx2, by2 = box_b
    inter_x1 = max(ax1, bx1)
    inter_y1 = max(ay1, by1)
    inter_x2 = min(ax2, bx2)
    inter_y2 = min(ay2, by2)
    inter_width = max(0.0, inter_x2 - inter_x1)
    inter_height = max(0.0, inter_y2 - inter_y1)
    inter_area = inter_width * inter_height
    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    union = area_a + area_b - inter_area
    return inter_area / union if union > 0 else 0.0


def coco_bbox_to_xyxy(bbox: list) -> list[float]:
    x, y, width, height = [float(value) for value in bbox]
    return [x, y, x + width, y + height]


def evaluate_model_sample(
    model,
    label_to_class: dict[int, str],
    data_dir: Path,
    device_name: str,
    sample_count: int,
    threshold: float,
    iou_threshold: float,
    seed: int,
) -> tuple[dict, list[dict]]:
    summary = dataset_summary(data_dir)
    coco = summary["coco"]
    grouped = annotations_by_image(coco)
    category_to_label = summary["category_to_label"]

    image_infos = [image_info for image_info in coco["images"] if grouped.get(image_info["id"])]
    random.seed(seed)
    selected = random.sample(image_infos, min(sample_count, len(image_infos)))
    device = torch.device(device_name)

    totals = defaultdict(int)
    rows = []

    for image_info in selected:
        image = Image.open(find_image_path(data_dir, image_info["file_name"])).convert("RGB")
        gt_items = []
        for annotation in grouped[image_info["id"]]:
            gt_items.append(
                {
                    "box": coco_bbox_to_xyxy(annotation["bbox"]),
                    "label": category_to_label[annotation["category_id"]],
                    "matched": False,
                }
            )

        with torch.no_grad():
            prediction = model([to_tensor(image).to(device)])[0]

        pred_items = []
        for box, label, score in zip(
            prediction["boxes"].detach().cpu().tolist(),
            prediction["labels"].detach().cpu().tolist(),
            prediction["scores"].detach().cpu().tolist(),
        ):
            if float(score) >= threshold:
                pred_items.append({"box": box, "label": int(label), "score": float(score)})

        pred_items.sort(key=lambda item: item["score"], reverse=True)

        tp = 0
        fp = 0
        for pred in pred_items:
            best_index = None
            best_iou = 0.0
            for index, gt in enumerate(gt_items):
                if gt["matched"] or gt["label"] != pred["label"]:
                    continue
                iou = box_iou(pred["box"], gt["box"])
                if iou > best_iou:
                    best_iou = iou
                    best_index = index

            if best_index is not None and best_iou >= iou_threshold:
                gt_items[best_index]["matched"] = True
                tp += 1
            else:
                fp += 1

        fn = sum(1 for gt in gt_items if not gt["matched"])
        totals["tp"] += tp
        totals["fp"] += fp
        totals["fn"] += fn
        rows.append(
            {
                "gambar": image_info["file_name"],
                "ground_truth": len(gt_items),
                "prediksi": len(pred_items),
                "tp": tp,
                "fp": fp,
                "fn": fn,
            }
        )

    precision = totals["tp"] / max(1, totals["tp"] + totals["fp"])
    recall = totals["tp"] / max(1, totals["tp"] + totals["fn"])
    f1 = 2 * precision * recall / max(1e-9, precision + recall)
    metrics = {
        "sample_images": len(selected),
        "tp": totals["tp"],
        "fp": totals["fp"],
        "fn": totals["fn"],
        "precision": precision,
        "recall": recall,
        "f1": f1,
    }
    return metrics, rows


def launch_training(command: list[str], log_path: Path) -> int:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    log_file = log_path.open("w", encoding="utf-8")
    process = subprocess.Popen(
        command,
        cwd=ROOT_DIR,
        stdout=log_file,
        stderr=subprocess.STDOUT,
        text=True,
    )
    log_file.close()
    return process.pid


def process_is_running(pid: int) -> bool:
    if os.name == "nt":
        result = subprocess.run(
            ["tasklist", "/FI", f"PID eq {pid}"],
            capture_output=True,
            text=True,
            check=False,
        )
        return str(pid) in result.stdout

    try:
        os.kill(pid, 0)
        return True
    except OSError:
        return False


def stop_process(pid: int) -> None:
    if os.name == "nt":
        subprocess.run(["taskkill", "/PID", str(pid), "/T", "/F"], check=False)
    else:
        os.kill(pid, 15)


def model_status(model_path: Path) -> dict:
    exists = model_path.exists()
    status = {"exists": exists, "path": model_path}
    if not exists:
        return status

    try:
        checkpoint = torch.load(model_path, map_location="cpu")
        status.update(
            {
                "epoch": checkpoint.get("epoch"),
                "train_loss": checkpoint.get("train_loss"),
                "val_loss": checkpoint.get("val_loss"),
                "backbone": checkpoint.get("backbone", "resnet50"),
                "classes": list(checkpoint.get("label_to_class", {}).values()),
            }
        )
    except Exception as error:
        status["error"] = str(error)
    return status


def read_log_tail(log_path: Path, max_chars: int = 9000) -> str:
    if not log_path.exists():
        return "Log belum tersedia."
    text = log_path.read_text(encoding="utf-8", errors="ignore")
    return text[-max_chars:] if text else "Log masih kosong."


def render_header() -> None:
    st.title("Deteksi Penyakit Tanaman Cabai")
    st.caption("Faster R-CNN berbasis citra digital dengan dataset COCO lokal.")


def render_sidebar() -> str:
    st.sidebar.write(f"Torch: `{torch.__version__}`")
    st.sidebar.write(f"CUDA: `{'tersedia' if torch.cuda.is_available() else 'tidak tersedia'}`")
    return st.sidebar.radio(
        "Menu",
        [
            "Prediksi Sehat/Sakit",
            "Dashboard",
            "Dataset",
            "Visualisasi",
            "Training Faster R-CNN",
            "Evaluasi Deteksi",
            "Deteksi Bounding Box",
        ],
    )


def render_dashboard_page() -> None:
    data_dir = DEFAULT_DATA_DIR
    model_path = DEFAULT_MODEL_PATH
    log_path = DEFAULT_LOG_PATH

    col1, col2, col3 = st.columns(3)
    dataset_ok = data_dir.exists() and (data_dir / "_annotations.coco.json").exists()
    model_ok = model_path.exists()
    log_ok = log_path.exists()
    col1.metric("Dataset", "siap" if dataset_ok else "belum ada")
    col2.metric("Model Faster R-CNN", "ada" if model_ok else "belum ada")
    col3.metric("Log Training", "ada" if log_ok else "belum ada")

    if dataset_ok:
        summary = dataset_summary(data_dir)
        st.subheader("Ringkasan Dataset")
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Gambar", summary["images"])
        m2.metric("File gambar", summary["existing_images"])
        m3.metric("Bounding box", summary["annotations"])
        m4.metric("Kelas", len(summary["rows"]))
        st.table(summary["rows"])

    st.subheader("Status Model Faster R-CNN")
    status = model_status(model_path)
    if status["exists"] and "error" not in status:
        c1, c2, c3 = st.columns(3)
        c1.metric("Epoch", status.get("epoch", "-"))
        c2.metric("Train loss", f"{status.get('train_loss', 0):.4f}")
        c3.metric("Val loss", f"{status.get('val_loss', 0):.4f}")
        st.write("Path:", model_path)
    elif status["exists"]:
        st.error(status["error"])
    else:
        st.info("Model training belum tersedia.")


def render_health_prediction_page() -> None:
    st.subheader("Prediksi Tanaman Cabai: Sehat atau Sakit")
    st.markdown(
        '<div class="small-note">Prediksi ini memakai model Faster R-CNN. '
        "Model mendeteksi objek/kelas pada gambar, lalu status kesehatan ditentukan dari kelas yang terdeteksi.</div>",
        unsafe_allow_html=True,
    )

    model_path = Path(
        st.text_input("Path model Faster R-CNN", value=str(DEFAULT_MODEL_PATH))
    ).expanduser()
    threshold = st.slider(
        "Confidence threshold",
        min_value=0.05,
        max_value=0.95,
        value=0.05,
        step=0.05,
        key="health_threshold",
    )
    uploaded_file = st.file_uploader(
        "Upload gambar cabai",
        type=["jpg", "jpeg", "png"],
        key="fasterrcnn_health_upload",
    )

    if uploaded_file is None:
        if not model_path.exists():
            st.warning("Model Faster R-CNN belum ada. Latih model dulu di menu Training Faster R-CNN.")
        return

    image = Image.open(uploaded_file).convert("RGB")
    left, right = st.columns([1, 1])
    left.image(image, caption="Gambar input", use_container_width=True)

    if not model_path.exists():
        right.error("Model Faster R-CNN belum ada.")
        right.code(
            "python train_fasterrcnn.py --epochs 5 --batch-size 2",
            language="powershell",
        )
        return

    if right.button("Prediksi sekarang", type="primary", use_container_width=True):
        try:
            device_name = "cuda" if torch.cuda.is_available() else "cpu"
            model, label_to_class = load_detector(str(model_path), device_name)
            tensor = to_tensor(image).to(torch.device(device_name))

            with torch.no_grad():
                prediction = model([tensor])[0]

            result_image, rows = draw_predictions(image, prediction, label_to_class, threshold)
            health = infer_health_from_detections(rows)

            right.metric("Hasil Prediksi", health["status"])
            if health["confidence"] > 0:
                right.metric("Confidence", f"{health['confidence']:.2%}")
            right.write(health["reason"])

            if health["status"] == "Sakit":
                right.warning("Tanaman cabai terindikasi sakit berdasarkan deteksi Faster R-CNN.")
            elif health["status"] == "Sehat":
                right.success("Tanaman cabai terindikasi sehat berdasarkan deteksi Faster R-CNN.")
            else:
                right.info("Model belum cukup yakin. Coba turunkan threshold atau tambahkan data anotasi.")

            left.image(result_image, caption="Hasil deteksi Faster R-CNN", use_container_width=True)
            if rows:
                right.table(rows)
            else:
                right.info("Tidak ada bounding box di atas threshold.")
        except Exception as error:
            right.error(f"Prediksi gagal: {error}")


def render_dataset_page() -> None:
    st.subheader("Dataset")
    data_dir = Path(st.text_input("Folder dataset", value=str(DEFAULT_DATA_DIR))).expanduser()

    if not data_dir.exists():
        st.error("Folder dataset tidak ditemukan.")
        return

    try:
        summary = dataset_summary(data_dir)
    except Exception as error:
        st.error(str(error))
        return

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Gambar COCO", summary["images"])
    c2.metric("File gambar", summary["existing_images"])
    c3.metric("Gambar beranotasi", summary["images_with_annotations"])
    c4.metric("Bounding box", summary["annotations"])

    st.code(folder_tree(data_dir), language="text")
    st.table(summary["rows"])

    actual_classes = [row["kelas"] for row in summary["rows"]]
    if sorted(actual_classes) != sorted(EXPECTED_SEVERITY_CLASSES):
        st.markdown(
            '<div class="warn-box">Dataset ini belum memakai 9 kelas severity skripsi. '
            "Training tetap memakai kelas aktual dari COCO JSON.</div>",
            unsafe_allow_html=True,
        )
    else:
        st.markdown(
            '<div class="ok-box">Kelas dataset sesuai dengan rancangan 9 kelas severity.</div>',
            unsafe_allow_html=True,
        )


def render_visualization_page() -> None:
    st.subheader("Visualisasi Bounding Box")
    data_dir = Path(st.text_input("Folder dataset", value=str(DEFAULT_DATA_DIR), key="viz_data")).expanduser()
    col1, col2 = st.columns(2)
    sample_count = col1.number_input("Jumlah gambar", min_value=1, max_value=20, value=5)
    seed = col2.number_input("Seed", min_value=0, value=42)

    if st.button("Tampilkan contoh", type="primary"):
        try:
            fig = make_visualization(data_dir, int(sample_count), int(seed))
            output_dir = ROOT_DIR / "outputs"
            output_dir.mkdir(exist_ok=True)
            output_path = output_dir / "sample_annotations.png"
            fig.savefig(output_path, dpi=160, bbox_inches="tight")
            st.pyplot(fig, clear_figure=True)
            st.success(f"Disimpan ke {output_path}")
        except Exception as error:
            st.error(str(error))


def render_training_page() -> None:
    st.subheader("Training Faster R-CNN")
    data_dir = Path(st.text_input("Folder dataset", value=str(DEFAULT_DATA_DIR), key="train_data")).expanduser()
    if not torch.cuda.is_available():
        st.warning(
            "CUDA/GPU tidak terdeteksi. Training Faster R-CNN di CPU sangat lama. "
            "Gunakan backbone mobilenet dan uji cepat dulu."
        )

    col1, col2, col3 = st.columns(3)
    epochs = col1.number_input("Epochs", min_value=1, max_value=100, value=1)
    batch_size = col2.number_input("Batch size", min_value=1, max_value=8, value=2)
    lr = col3.number_input("Learning rate", min_value=0.0001, max_value=0.1, value=0.005, format="%.4f")

    col4, col5, col6 = st.columns(3)
    backbone = col4.selectbox("Backbone", ["mobilenet", "resnet50"])
    val_split = col5.slider("Valid split", min_value=0.05, max_value=0.4, value=0.2)
    pretrained = col6.checkbox("Pretrained COCO", value=True)

    with st.expander("Parameter cepat"):
        quick = st.checkbox("Batasi jumlah data untuk uji cepat", value=not torch.cuda.is_available())
        max_train = st.number_input("Max train samples", min_value=1, value=40)
        max_val = st.number_input("Max valid samples", min_value=1, value=10)
        min_size = st.number_input("Min image size", min_value=224, max_value=1024, value=320, step=32)
        max_size = st.number_input("Max image size", min_value=320, max_value=1600, value=640, step=32)

    command = [
        sys.executable,
        "train_fasterrcnn.py",
        "--data-dir",
        str(data_dir),
        "--output-dir",
        str(DEFAULT_OUTPUT_DIR),
        "--epochs",
        str(int(epochs)),
        "--batch-size",
        str(int(batch_size)),
        "--lr",
        str(float(lr)),
        "--backbone",
        backbone,
        "--val-split",
        str(float(val_split)),
        "--min-size",
        str(int(min_size)),
        "--max-size",
        str(int(max_size)),
    ]
    if pretrained:
        command.append("--pretrained")
    if quick:
        command.extend(["--max-train-samples", str(int(max_train))])
        command.extend(["--max-val-samples", str(int(max_val))])

    st.code(" ".join(command), language="powershell")

    col_a, col_b, col_c = st.columns(3)
    if col_a.button("Cek dataset", use_container_width=True):
        result = subprocess.run(
            [sys.executable, "train_fasterrcnn.py", "--data-dir", str(data_dir), "--check-data-only"],
            cwd=ROOT_DIR,
            capture_output=True,
            text=True,
            check=False,
        )
        st.code((result.stdout or "") + (result.stderr or ""), language="text")

    existing_pid = st.session_state.get("training_pid")
    training_is_running = bool(existing_pid and process_is_running(int(existing_pid)))
    if training_is_running:
        col_b.warning(f"Training masih berjalan. PID: {existing_pid}")
    elif col_b.button("Mulai training", type="primary", use_container_width=True):
        try:
            pid = launch_training(command, DEFAULT_LOG_PATH)
            st.session_state.training_pid = pid
            st.success(f"Training berjalan. PID: {pid}")
        except Exception as error:
            st.error(str(error))

    if "training_pid" in st.session_state:
        pid = int(st.session_state.training_pid)
        running = process_is_running(pid)
        col_c.metric("Status proses", "jalan" if running else "selesai")
        if running and col_c.button("Stop", use_container_width=True):
            stop_process(pid)
            st.warning(f"Process {pid} dihentikan.")

    st.subheader("Log Training")
    st.code(read_log_tail(DEFAULT_LOG_PATH), language="text")


def render_evaluation_page() -> None:
    st.subheader("Evaluasi Model")
    data_dir = Path(st.text_input("Folder dataset", value=str(DEFAULT_DATA_DIR), key="eval_data")).expanduser()
    model_path = Path(st.text_input("Path model", value=str(DEFAULT_MODEL_PATH), key="eval_model")).expanduser()

    col1, col2, col3 = st.columns(3)
    sample_count = col1.number_input("Jumlah sampel", min_value=1, max_value=100, value=20)
    threshold = col2.slider("Confidence", min_value=0.05, max_value=0.95, value=0.5, step=0.05)
    iou_threshold = col3.slider("IoU match", min_value=0.1, max_value=0.9, value=0.5, step=0.05)
    seed = st.number_input("Seed evaluasi", min_value=0, value=42)

    if not model_path.exists():
        st.error("Model belum ditemukan.")
        return

    if st.button("Jalankan evaluasi", type="primary"):
        try:
            device_name = "cuda" if torch.cuda.is_available() else "cpu"
            model, label_to_class = load_detector(str(model_path), device_name)
            metrics, rows = evaluate_model_sample(
                model=model,
                label_to_class=label_to_class,
                data_dir=data_dir,
                device_name=device_name,
                sample_count=int(sample_count),
                threshold=float(threshold),
                iou_threshold=float(iou_threshold),
                seed=int(seed),
            )

            c1, c2, c3, c4 = st.columns(4)
            c1.metric("Precision", f"{metrics['precision']:.3f}")
            c2.metric("Recall", f"{metrics['recall']:.3f}")
            c3.metric("F1", f"{metrics['f1']:.3f}")
            c4.metric("Sampel", metrics["sample_images"])
            st.table(rows)
        except Exception as error:
            st.error(str(error))


def render_detection_page() -> None:
    st.subheader("Deteksi Gambar")
    model_path = Path(st.text_input("Path model", value=str(DEFAULT_MODEL_PATH))).expanduser()
    threshold = st.slider("Confidence threshold", min_value=0.05, max_value=0.95, value=0.5)
    uploaded_file = st.file_uploader("Upload gambar cabai", type=["jpg", "jpeg", "png"])

    if uploaded_file is None:
        return

    image = Image.open(uploaded_file).convert("RGB")
    st.image(image, caption="Gambar input", use_container_width=True)

    if not model_path.exists():
        st.error("Model belum ada. Jalankan training terlebih dahulu.")
        return

    if st.button("Deteksi", type="primary"):
        try:
            device_name = "cuda" if torch.cuda.is_available() else "cpu"
            model, label_to_class = load_detector(str(model_path), device_name)
            tensor = to_tensor(image).to(torch.device(device_name))
            with torch.no_grad():
                prediction = model([tensor])[0]

            result_image, rows = draw_predictions(image, prediction, label_to_class, threshold)
            output_dir = ROOT_DIR / "outputs"
            output_dir.mkdir(exist_ok=True)
            output_path = output_dir / "last_detection.png"
            result_image.save(output_path)

            st.image(result_image, caption="Hasil deteksi", use_container_width=True)
            if rows:
                st.table(rows)
            else:
                st.info("Tidak ada objek di atas threshold.")
            st.success(f"Hasil disimpan ke {output_path}")
        except Exception as error:
            st.error(str(error))


def main() -> None:
    render_header()
    page = render_sidebar()

    if page == "Prediksi Sehat/Sakit":
        render_health_prediction_page()
    elif page == "Dashboard":
        render_dashboard_page()
    elif page == "Dataset":
        render_dataset_page()
    elif page == "Visualisasi":
        render_visualization_page()
    elif page == "Training Faster R-CNN":
        render_training_page()
    elif page == "Evaluasi Deteksi":
        render_evaluation_page()
    else:
        render_detection_page()


if __name__ == "__main__":
    main()
