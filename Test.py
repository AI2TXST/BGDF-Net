import argparse
import csv
import time
import contextlib
from collections import defaultdict
from pathlib import Path
import cv2
import numpy as np
from PIL import Image, ImageDraw
from tqdm import tqdm
import torch
from model import CLASS_NAMES, GENERIC_CRACK_CLASS_ID, UncertaintyFusionUNet, class_name

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}


def parse_args():
    parser = argparse.ArgumentParser(
        description="bbox-conditioned inference and evaluation matched to training."
    )
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument(
        "--weights",
        choices=["student", "ema"],
        default="student",
        help="Checkpoint weights to load.",
    )
    parser.add_argument("--images", type=Path, required=True, help="Test intensity/image directory.")
    parser.add_argument(
        "--range",
        dest="range_dir",
        type=Path,
        default=None,
        help="Optional aligned range/RGB second-modality directory.",
    )
    parser.add_argument("--boxes", type=Path, required=True, help="YOLO bbox TXT directory.")
    parser.add_argument("--masks", type=Path, default=None, help="Optional raster GT-mask directory.")
    parser.add_argument(
        "--polygons",
        "--polygon",
        dest="polygons",
        type=Path,
        default=None,
        help="Optional YOLO polygon GT directory.",
    )
    parser.add_argument(
        "--no_gt",
        action="store_true",
        help="Run prediction-only inference without loading GT or computing metrics.",
    )
    parser.add_argument(
        "--mask_suffix", default="", help="Suffix added to image stem when finding raster masks."
    )
    parser.add_argument(
        "--range_suffix", default="", help="Suffix added to image stem when finding range images."
    )
    parser.add_argument("--class_mode", choices=["auto", "binary", "multiclass"], default="auto")
    parser.add_argument("--modality", choices=["both", "intensity", "range"], default="both")
    parser.add_argument("--preprocess_mode", choices=["auto", "resize", "dynamic_pad", "pad"], default="auto")
    parser.add_argument("--target_size", type=int, default=640)
    parser.add_argument("--pad_multiple", type=int, default=16)
    parser.add_argument(
        "--channel_mode",
        choices=["auto", "rgb", "grayscale_repeat"],
        default="auto",
        help="Use rgb for public binary checkpoints and grayscale_repeat for strict ACP.",
    )
    parser.add_argument(
        "--threshold",
        type=float,
        default=None,
        help="Prediction threshold. Default: use checkpoint training threshold, otherwise 0.5.",
    )
    parser.add_argument(
        "--postprocess",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Apply class-aware mask cleanup after thresholding.",
    )
    parser.add_argument(
        "--min_component_area",
        type=int,
        default=30,
        help="Minimum connected-component area for broad classes.",
    )
    parser.add_argument(
        "--thin_min_component_area",
        type=int,
        default=8,
        help="Minimum connected-component area for thin crack classes.",
    )
    parser.add_argument(
        "--opening_kernel", type=int, default=0, help="Opening kernel for broad classes; disabled by default."
    )
    parser.add_argument(
        "--closing_kernel",
        type=int,
        default=0,
        help="Closing kernel for thin crack classes; disabled by default.",
    )
    parser.add_argument(
        "--global_noise_cleanup",
        action=argparse.BooleanOptionalAction,
        default=None,
        help=(
            "Apply the same image-level connected-component cleanup used by training "
            "validation. Default: use checkpoint setting, otherwise enabled."
        ),
    )
    parser.add_argument(
        "--global_min_area",
        type=int,
        default=None,
        help="Global cleanup area threshold. Default: checkpoint value, otherwise 180.",
    )
    parser.add_argument(
        "--global_min_extent",
        type=int,
        default=None,
        help="Global cleanup max-extent threshold. Default: checkpoint value, otherwise 130.",
    )
    parser.add_argument(
        "--precision",
        choices=["auto", "bf16", "fp32"],
        default="auto",
        help=(
            "Inference precision. 'auto' follows checkpoint training precision; "
            "BF16 requires CUDA BF16 support."
        ),
    )
    parser.add_argument(
        "--profile_complexity",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Report parameters and, when THOP is installed, FLOPs/GFLOPs.",
    )
    parser.add_argument(
        "--warmup_runs",
        type=int,
        default=10,
        help="Untimed model warm-up forwards before the measured inference loop.",
    )
    parser.add_argument(
        "--boundary_tolerance",
        type=int,
        default=2,
        help="Boundary matching tolerance in pixels for BF score.",
    )
    parser.add_argument(
        "--instance_batch_size",
        type=int,
        default=8,
        help="Prompted instances per forward batch; 8 matches Training_Final.py.",
    )
    parser.add_argument(
        "--clip_to_box",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Restore checkpoint evaluation clipping unless explicitly overridden.",
    )
    parser.add_argument("--invert_mask", action="store_true")
    parser.add_argument("--output_dir", type=Path, required=True)
    parser.add_argument("--no_overlays", action="store_true")
    parser.add_argument("--max_images", type=int, default=None)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    return parser.parse_args()


def scale_to_uint8(array):
    if array is None:
        return None
    if array.dtype == np.uint8:
        return array
    array = array.astype(np.float32)
    finite = np.isfinite(array)
    if not finite.any():
        return np.zeros(array.shape, dtype=np.uint8)
    low = float(np.nanmin(array))
    high = float(np.nanmax(array))
    if high <= low + 1e-08:
        return np.zeros(array.shape, dtype=np.uint8)
    return ((array - low) / (high - low) * 255.0).clip(0, 255).astype(np.uint8)


def to_rgb(array):
    array = scale_to_uint8(array)
    if array.ndim == 2:
        return np.repeat(array[..., None], 3, axis=2)
    if array.ndim != 3:
        raise ValueError(f"Unsupported image shape: {array.shape}")
    if array.shape[2] == 3:
        return cv2.cvtColor(array, cv2.COLOR_BGR2RGB)
    if array.shape[2] == 4:
        return cv2.cvtColor(array, cv2.COLOR_BGRA2RGB)
    raise ValueError(f"Expected 1, 3, or 4 channels; got {array.shape}")


def load_rgb(path):
    raw = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if raw is None:
        raise FileNotFoundError(f"Could not read: {path}")
    return to_rgb(raw)


def rgb_to_gray(rgb):
    return cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)


def apply_channel_mode(rgb, mode):
    if mode == "rgb":
        return rgb
    if mode == "grayscale_repeat":
        gray = rgb_to_gray(rgb)
        return np.repeat(gray[..., None], 3, axis=2)
    raise ValueError(mode)


def find_file(directory, stem, suffix="", extensions=None):
    if directory is None:
        return None
    extensions = extensions or IMAGE_EXTENSIONS
    for extension in extensions:
        candidate = directory / f"{stem}{suffix}{extension}"
        if candidate.exists():
            return candidate
    return None


def list_images(directory):
    return sorted(
        (path for path in directory.rglob("*") if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS)
    )


def padded_dimension(size, multiple):
    return (int(size) + int(multiple) - 1) // int(multiple) * int(multiple)


def pad_bottom_right(array, target_h, target_w):
    h, w = array.shape[:2]
    if array.ndim == 2:
        padding = ((0, target_h - h), (0, target_w - w))
    else:
        padding = ((0, target_h - h), (0, target_w - w), (0, 0))
    return np.pad(array, padding, mode="constant", constant_values=0)


def preprocess(intensity_rgb, range_rgb, args, channels_per_modality):
    if range_rgb is None:
        range_rgb = np.zeros_like(intensity_rgb)
    if range_rgb.shape[:2] != intensity_rgb.shape[:2]:
        range_rgb = cv2.resize(
            range_rgb, (intensity_rgb.shape[1], intensity_rgb.shape[0]), interpolation=cv2.INTER_LINEAR
        )
    intensity_rgb = apply_channel_mode(intensity_rgb, args.channel_mode)
    range_rgb = apply_channel_mode(range_rgb, args.channel_mode)
    original_h, original_w = intensity_rgb.shape[:2]
    if args.preprocess_mode == "resize":
        model_h = args.target_size
        model_w = args.target_size
        intensity_rgb = cv2.resize(intensity_rgb, (model_w, model_h), interpolation=cv2.INTER_LINEAR)
        range_rgb = cv2.resize(range_rgb, (model_w, model_h), interpolation=cv2.INTER_LINEAR)
    elif args.preprocess_mode == "dynamic_pad":
        model_h = padded_dimension(original_h, args.pad_multiple)
        model_w = padded_dimension(original_w, args.pad_multiple)
    else:
        model_h = args.target_size
        model_w = args.target_size
        if original_h > model_h or original_w > model_w:
            raise ValueError(f"Image {(original_h, original_w)} exceeds pad canvas {(model_h, model_w)}.")
    if channels_per_modality == 1:
        intensity = rgb_to_gray(intensity_rgb).astype(np.float32) / 255.0
        range_image = rgb_to_gray(range_rgb).astype(np.float32) / 255.0
    elif channels_per_modality == 3:
        intensity = intensity_rgb.astype(np.float32) / 255.0
        range_image = range_rgb.astype(np.float32) / 255.0
    else:
        raise ValueError(f"Checkpoint expects unsupported modality channels: {channels_per_modality}")
    if args.modality == "intensity":
        range_image.fill(0.0)
    elif args.modality == "range":
        intensity.fill(0.0)
    if not args.use_range_input:
        range_image.fill(0.0)
    intensity = pad_bottom_right(intensity, model_h, model_w)
    range_image = pad_bottom_right(range_image, model_h, model_w)
    if channels_per_modality == 1:
        modal = np.stack([intensity, range_image], axis=0)
    else:
        modal = np.concatenate([intensity.transpose(2, 0, 1), range_image.transpose(2, 0, 1)], axis=0)
    metadata = {"original_h": original_h, "original_w": original_w, "model_h": model_h, "model_w": model_w}
    return modal.astype(np.float32), metadata


def parse_yolo_boxes(path, width, height, class_mode):
    records = []
    for line in path.read_text(encoding="utf-8", errors="ignore").splitlines():
        parts = line.strip().split()
        if len(parts) < 5:
            continue
        try:
            class_id = int(float(parts[0]))
            cx, cy, bw, bh = map(float, parts[1:5])
        except ValueError:
            continue
        if class_mode == "binary":
            model_class_id = 0
            semantic_class_id = 0
        else:
            model_class_id = class_id
            semantic_class_id = class_id
        cx *= width
        cy *= height
        bw *= width
        bh *= height
        x1 = int(round(cx - bw / 2))
        y1 = int(round(cy - bh / 2))
        x2 = int(round(cx + bw / 2))
        y2 = int(round(cy + bh / 2))
        x1 = int(np.clip(x1, 0, width - 1))
        y1 = int(np.clip(y1, 0, height - 1))
        x2 = int(np.clip(x2, 0, width - 1))
        y2 = int(np.clip(y2, 0, height - 1))
        if x2 <= x1 or y2 <= y1:
            continue
        records.append(
            {
                "source_class_id": class_id,
                "model_class_id": model_class_id,
                "semantic_class_id": semantic_class_id,
                "box": [x1, y1, x2, y2],
            }
        )
    return records


def make_box_mask(height, width, box):
    x1, y1, x2, y2 = map(int, box)
    output = np.zeros((height, width), dtype=np.float32)
    output[max(0, y1) : min(height, y2 + 1), max(0, x1) : min(width, x2 + 1)] = 1.0
    return output


def scale_box(box, source_w, source_h, target_w, target_h):
    sx = target_w / float(source_w)
    sy = target_h / float(source_h)
    x1, y1, x2, y2 = box
    return [int(round(x1 * sx)), int(round(y1 * sy)), int(round(x2 * sx)), int(round(y2 * sy))]


def polygon_to_mask(line, width, height):
    parts = line.strip().split()
    if len(parts) < 7:
        return None
    try:
        class_id = int(float(parts[0]))
        coordinates = list(map(float, parts[1:]))
    except ValueError:
        return None
    if len(coordinates) % 2:
        coordinates = coordinates[:-1]
    points = []
    for index in range(0, len(coordinates), 2):
        x = int(np.clip(round(coordinates[index] * width), 0, width - 1))
        y = int(np.clip(round(coordinates[index + 1] * height), 0, height - 1))
        points.append([x, y])
    if len(points) < 3:
        return None
    points = np.asarray(points, dtype=np.int32)
    mask = np.zeros((height, width), dtype=np.uint8)
    cv2.fillPoly(mask, [points], 1)
    box = [int(points[:, 0].min()), int(points[:, 1].min()), int(points[:, 0].max()), int(points[:, 1].max())]
    return {"class_id": class_id, "mask": mask.astype(bool), "box": box}


def bbox_iou(first, second):
    ax1, ay1, ax2, ay2 = first
    bx1, by1, bx2, by2 = second
    ix1 = max(ax1, bx1)
    iy1 = max(ay1, by1)
    ix2 = min(ax2, bx2)
    iy2 = min(ay2, by2)
    intersection = max(0, ix2 - ix1 + 1) * max(0, iy2 - iy1 + 1)
    area_a = max(0, ax2 - ax1 + 1) * max(0, ay2 - ay1 + 1)
    area_b = max(0, bx2 - bx1 + 1) * max(0, by2 - by1 + 1)
    return intersection / max(1, area_a + area_b - intersection)


def group_polygons_by_boxes(polygons, records, height, width, class_mode):

    grouped = [None] * len(records)
    assignments = defaultdict(list)
    for polygon_index, polygon in enumerate(polygons):
        polygon_mask = np.asarray(polygon["mask"], dtype=bool)
        polygon_area = int(polygon_mask.sum())
        if polygon_area <= 0:
            continue
        polygon_class = 0 if class_mode == "binary" else int(polygon["class_id"])
        candidates = []
        for box_index, record in enumerate(records):
            box_class = 0 if class_mode == "binary" else int(record["source_class_id"])
            if box_class != polygon_class:
                continue
            x1, y1, x2, y2 = map(int, record["box"])
            intersection = int(polygon_mask[y1 : y2 + 1, x1 : x2 + 1].sum())
            if intersection <= 0:
                continue
            inside_fraction = intersection / max(1, polygon_area)
            polygon_box_iou = bbox_iou(record["box"], polygon["box"])
            candidates.append((inside_fraction, polygon_box_iou, intersection, -box_index, box_index))
        if not candidates:
            continue
        best_box_index = max(candidates)[-1]
        assignments[best_box_index].append(polygon_index)
    for box_index, record in enumerate(records):
        polygon_indices = assignments.get(box_index, [])
        if not polygon_indices:
            continue
        union_mask = np.zeros((height, width), dtype=bool)
        for polygon_index in polygon_indices:
            union_mask |= np.asarray(polygons[polygon_index]["mask"], dtype=bool)
        box_mask = make_box_mask(height, width, record["box"]).astype(bool)
        union_mask &= box_mask
        if not union_mask.any():
            continue
        ys, xs = np.where(union_mask)
        union_box = [int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())]
        grouped[box_index] = {
            "mask": union_mask,
            "box": union_box,
            "polygon_indices": polygon_indices,
            "num_polygons": len(polygon_indices),
            "box_iou": float(bbox_iou(record["box"], union_box)),
        }
    return grouped


def load_gt(image_stem, records, width, height, args):
    if args.no_gt:
        return [None] * len(records), None, None, 0
    if args.masks is not None:
        mask_path = find_file(args.masks, image_stem, suffix=args.mask_suffix)
        if mask_path is None:
            raise FileNotFoundError(f"Missing GT mask for {image_stem}")
        mask = cv2.imread(str(mask_path), cv2.IMREAD_UNCHANGED)
        if mask is None:
            raise FileNotFoundError(f"Could not read GT mask: {mask_path}")
        if mask.ndim == 3:
            mask = cv2.cvtColor(mask, cv2.COLOR_BGR2GRAY)
        if mask.shape != (height, width):
            mask = cv2.resize(mask, (width, height), interpolation=cv2.INTER_NEAREST)
        full_gt = mask > 0
        if args.invert_mask:
            full_gt = ~full_gt
        grouped = []
        for record in records:
            instance_mask = full_gt & make_box_mask(height, width, record["box"]).astype(bool)
            if not instance_mask.any():
                grouped.append(None)
                continue
            ys, xs = np.where(instance_mask)
            grouped.append(
                {
                    "mask": instance_mask,
                    "box": [int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())],
                    "polygon_indices": [],
                    "num_polygons": 0,
                    "box_iou": float(
                        bbox_iou(record["box"], [int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())])
                    ),
                }
            )
        return grouped, full_gt, str(mask_path), 0
    if args.polygons is not None:
        polygon_path = args.polygons / f"{image_stem}.txt"
        if not polygon_path.exists():
            raise FileNotFoundError(f"Missing polygon annotation: {polygon_path}")
        polygons = []
        for line in polygon_path.read_text(encoding="utf-8", errors="ignore").splitlines():
            parsed = polygon_to_mask(line, width, height)
            if parsed is not None:
                polygons.append(parsed)
        if not polygons:
            raise RuntimeError(f"No valid GT polygons in {polygon_path}")
        grouped = group_polygons_by_boxes(polygons, records, height, width, args.class_mode)
        full_gt = np.zeros((height, width), dtype=bool)
        for polygon in polygons:
            full_gt |= np.asarray(polygon["mask"], dtype=bool)
        return grouped, full_gt, str(polygon_path), len(polygons)
    return [None] * len(records), None, None, 0


def validate_morphology_kernel(value, name):
    value = int(value)
    if value < 0 or (value > 1 and value % 2 == 0):
        raise ValueError(f"{name} must be 0, 1, or a positive odd integer.")
    return value


def remove_small_components(mask, min_area):
    mask = mask.astype(np.uint8)
    if min_area <= 1 or mask.max() == 0:
        return mask.astype(bool)
    count, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    output = np.zeros_like(mask, dtype=np.uint8)
    for component_id in range(1, count):
        if int(stats[component_id, cv2.CC_STAT_AREA]) >= int(min_area):
            output[labels == component_id] = 1
    return output.astype(bool)


def postprocess_prediction(prediction, class_id, class_mode, box, args):
    prediction = prediction.astype(np.uint8)
    thin_class_ids = {0, 1, 3, 4, 6, 7, 9}
    is_thin = class_mode == "binary" or int(class_id) in thin_class_ids
    if is_thin and args.closing_kernel > 1:
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (args.closing_kernel, args.closing_kernel))
        prediction = cv2.morphologyEx(prediction, cv2.MORPH_CLOSE, kernel)
    elif not is_thin and args.opening_kernel > 1:
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (args.opening_kernel, args.opening_kernel))
        prediction = cv2.morphologyEx(prediction, cv2.MORPH_OPEN, kernel)
    min_area = args.thin_min_component_area if is_thin else args.min_component_area
    prediction = remove_small_components(prediction, min_area)
    if args.clip_to_box:
        prediction &= make_box_mask(prediction.shape[0], prediction.shape[1], box).astype(bool)
    return prediction.astype(bool)


def clean_global_prediction_masks(predictions, min_area=180, min_extent=130):
    if not predictions:
        return predictions
    union = np.zeros_like(np.asarray(predictions[0], dtype=bool), dtype=np.uint8)
    for prediction in predictions:
        union |= np.asarray(prediction, dtype=bool).astype(np.uint8)
    number, labels, stats, _ = cv2.connectedComponentsWithStats(union, connectivity=8)
    cleaned_union = union.astype(bool)
    for component_id in range(1, number):
        area = int(stats[component_id, cv2.CC_STAT_AREA])
        width = int(stats[component_id, cv2.CC_STAT_WIDTH])
        height = int(stats[component_id, cv2.CC_STAT_HEIGHT])
        if area < int(min_area) and max(width, height) < int(min_extent):
            cleaned_union[labels == component_id] = False
    return [np.asarray(prediction, dtype=bool) & cleaned_union for prediction in predictions]


def mask_boundary(mask):
    mask = mask.astype(np.uint8)
    if mask.max() == 0:
        return np.zeros_like(mask, dtype=bool)
    eroded = cv2.erode(mask, np.ones((3, 3), dtype=np.uint8), iterations=1)
    return mask.astype(bool) & ~eroded.astype(bool)


def boundary_f_score(prediction, target, tolerance=2):
    prediction = prediction.astype(bool)
    target = target.astype(bool)
    pred_boundary = mask_boundary(prediction)
    target_boundary = mask_boundary(target)
    pred_count = int(pred_boundary.sum())
    target_count = int(target_boundary.sum())
    if pred_count == 0 and target_count == 0:
        return 1.0
    if pred_count == 0 or target_count == 0:
        return 0.0
    tolerance = max(0, int(tolerance))
    if tolerance == 0:
        pred_dilated = pred_boundary
        target_dilated = target_boundary
    else:
        kernel_size = 2 * tolerance + 1
        kernel = np.ones((kernel_size, kernel_size), dtype=np.uint8)
        pred_dilated = cv2.dilate(pred_boundary.astype(np.uint8), kernel, iterations=1).astype(bool)
        target_dilated = cv2.dilate(target_boundary.astype(np.uint8), kernel, iterations=1).astype(bool)
    matched_pred = int(np.logical_and(pred_boundary, target_dilated).sum())
    matched_target = int(np.logical_and(target_boundary, pred_dilated).sum())
    boundary_precision = matched_pred / pred_count
    boundary_recall = matched_target / target_count
    return 2.0 * boundary_precision * boundary_recall / max(1e-12, boundary_precision + boundary_recall)


def metrics(prediction, target, boundary_tolerance=2):
    prediction = prediction.astype(bool)
    target = target.astype(bool)
    tp = int(np.logical_and(prediction, target).sum())
    fp = int(np.logical_and(prediction, ~target).sum())
    fn = int(np.logical_and(~prediction, target).sum())
    precision = tp / max(1, tp + fp)
    recall = tp / max(1, tp + fn)
    f1 = 2.0 * precision * recall / max(1e-12, precision + recall)
    return {
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "dice": 2.0 * tp / max(1, 2 * tp + fp + fn),
        "iou": tp / max(1, tp + fp + fn),
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "bf": boundary_f_score(prediction, target, tolerance=boundary_tolerance),
    }


def normalize_state_dict(state_dict):
    prefixes = ("module.", "model.", "student.", "ema_teacher.")
    output = dict(state_dict)
    changed = True
    while changed and output:
        changed = False
        for prefix in prefixes:
            if all(key.startswith(prefix) for key in output):
                output = {key[len(prefix) :]: value for key, value in output.items()}
                changed = True
                break
    return output


def checkpoint_state(checkpoint, requested):
    candidates = (
        ["ema_state_dict", "state_dict", "model_state_dict"]
        if requested == "ema"
        else ["student_state_dict", "state_dict", "model_state_dict"]
    )
    for key in candidates:
        value = checkpoint.get(key)
        if isinstance(value, dict):
            return normalize_state_dict(value), key
    if isinstance(checkpoint, dict) and any(key.endswith(".weight") for key in checkpoint):
        return normalize_state_dict(checkpoint), "raw_state_dict"
    raise KeyError(f"No {requested} state dictionary. Available keys: {sorted(checkpoint)}")


def infer_architecture(checkpoint, state_dict, args):
    first = state_dict.get("i1.net.0.weight")
    if first is None:
        raise KeyError(
            "Missing i1.net.0.weight; checkpoint does not match model_ablation.UncertaintyFusionUNet."
        )
    metadata = {}
    for key in ("config", "checkpoint_config", "architecture"):
        if isinstance(checkpoint.get(key), dict):
            metadata.update(checkpoint[key])
    use_class_conditioning = "class_embedding.weight" in state_dict
    use_local_refinement = any(key.startswith("local1.") for key in state_dict)
    num_classes = (
        int(state_dict["class_embedding.weight"].shape[0])
        if use_class_conditioning
        else int(metadata.get("num_classes", 1))
    )
    return {
        "base": int(metadata.get("base_channels", first.shape[0])),
        "num_classes": num_classes,
        "use_class_conditioning": use_class_conditioning,
        "use_gated_fusion": bool(metadata.get("use_gated_fusion", True)),
        "use_atrous_context": any(key.startswith("context.branches.") for key in state_dict),
        "atrous_dilations": tuple(metadata.get("atrous_dilations", (1, 2, 4))),
        "channels_per_modality": int(metadata.get("channels_per_modality", first.shape[1])),
        "use_local_refinement": use_local_refinement,
        "use_bottleneck": any(key.startswith("bottleneck.net.") for key in state_dict),
    }


def resolve_runtime_settings(args, architecture, checkpoint):
    config = checkpoint.get("config", {}) if isinstance(checkpoint.get("config"), dict) else {}
    channels = int(architecture["channels_per_modality"])
    num_classes = int(architecture["num_classes"])
    inferred_class_mode = "binary" if num_classes == 1 else "multiclass"
    strict_acp = bool(config.get("strict_acp_mode", channels == 1))
    inferred_preprocess_mode = "dynamic_pad" if strict_acp or num_classes > 1 else "resize"
    inferred_channel_mode = "grayscale_repeat" if strict_acp else "rgb"
    if args.class_mode == "auto":
        args.class_mode = inferred_class_mode
    elif args.class_mode != inferred_class_mode:
        raise ValueError(
            f"--class_mode={args.class_mode} conflicts with checkpoint "
            f"num_classes={num_classes} ({inferred_class_mode})."
        )
    if args.preprocess_mode == "auto":
        args.preprocess_mode = inferred_preprocess_mode
    if args.channel_mode == "auto":
        args.channel_mode = inferred_channel_mode
    if channels == 1 and args.channel_mode != "grayscale_repeat":
        raise ValueError(
            "This checkpoint expects one grayscale channel per modality; "
            "use --channel_mode grayscale_repeat or auto."
        )
    if channels == 3 and args.channel_mode != "rgb":
        raise ValueError("This checkpoint expects RGB channels per modality; use --channel_mode rgb or auto.")
    # Match the training checkpoint unless explicitly overridden.
    if args.threshold is None:
        args.threshold = float(config.get("prediction_threshold", 0.5))
    if args.global_noise_cleanup is None:
        args.global_noise_cleanup = bool(config.get("global_noise_cleanup", True))
    if args.global_min_area is None:
        args.global_min_area = int(config.get("global_min_area", 180))
    if args.global_min_extent is None:
        args.global_min_extent = int(config.get("global_min_extent", 130))
    if args.precision == "auto":
        training_precision = str(config.get("training_precision", "")).lower()
        amp_dtype = str(config.get("amp_dtype", "")).lower()
        args.precision = (
            "bf16" if training_precision == "bf16" or amp_dtype in {"bf16", "bfloat16"} else "fp32"
        )
    # Training_Final.py applies this switch after selecting the modality.
    # Restoring it is necessary for checkpoints trained with no_range.
    args.use_range_input = bool(config.get("use_range_input", True))
    args.use_bbox_prompt = bool(config.get("use_bbox_prompt", True))
    if args.clip_to_box is None:
        args.clip_to_box = bool(config.get("use_bbox_eval_clip", True))
    device_type = torch.device(args.device).type
    if args.precision == "bf16":
        if device_type != "cuda":
            raise RuntimeError("--precision bf16 requires CUDA. Use --precision fp32 on CPU.")
        if not torch.cuda.is_bf16_supported():
            raise RuntimeError(
                "BF16 inference requested, but this GPU/PyTorch build does not "
                "report BF16 support. Use --precision fp32 instead."
            )
    if not 0.0 < float(args.threshold) < 1.0:
        raise ValueError("--threshold must be in (0, 1).")
    if int(args.global_min_area) < 0:
        raise ValueError("--global_min_area must be >= 0.")
    if int(args.global_min_extent) < 0:
        raise ValueError("--global_min_extent must be >= 0.")
    if int(args.warmup_runs) < 0:
        raise ValueError("--warmup_runs must be >= 0.")
    if int(args.instance_batch_size) <= 0:
        raise ValueError("--instance_batch_size must be positive.")
    settings = {
        "class_mode": args.class_mode,
        "preprocess_mode": args.preprocess_mode,
        "channel_mode": args.channel_mode,
        "target_size": args.target_size,
        "pad_multiple": args.pad_multiple,
        "threshold": args.threshold,
        "precision": args.precision,
        "instance_batch_size": args.instance_batch_size,
        "use_range_input": args.use_range_input,
        "use_bbox_prompt": args.use_bbox_prompt,
        "clip_to_box": args.clip_to_box,
        "global_noise_cleanup": args.global_noise_cleanup,
        "global_min_area": args.global_min_area,
        "global_min_extent": args.global_min_extent,
        **architecture,
    }
    print("Inference settings:", settings)


def inference_autocast(args):
    """Use BF16 autocast only when requested on CUDA."""
    if torch.device(args.device).type == "cuda" and args.precision == "bf16":
        return torch.amp.autocast("cuda", dtype=torch.bfloat16)
    return contextlib.nullcontext()


def synchronize_device(device):
    if torch.device(device).type == "cuda":
        torch.cuda.synchronize()


def representative_input_shape(images, args, architecture):
    """Return one representative NCHW input shape for complexity profiling/warm-up."""
    if not images:
        return None
    channels = 2 * int(architecture["channels_per_modality"])
    if args.preprocess_mode in {"resize", "pad"}:
        model_h = int(args.target_size)
        model_w = int(args.target_size)
    elif args.preprocess_mode == "dynamic_pad":
        sample = load_rgb(images[0])
        h, w = sample.shape[:2]
        model_h = padded_dimension(h, args.pad_multiple)
        model_w = padded_dimension(w, args.pad_multiple)
    else:
        raise ValueError(f"Unsupported preprocess mode: {args.preprocess_mode}")
    return (1, channels, model_h, model_w)


class _ComplexityWrapper(torch.nn.Module):
    """Expose a two-input forward for THOP while preserving model class conditioning."""

    def __init__(self, model, use_class_conditioning):
        super().__init__()
        self.model = model
        self.use_class_conditioning = bool(use_class_conditioning)

    def forward(self, modal, boxmask):
        if self.use_class_conditioning:
            class_ids = torch.zeros(modal.shape[0], dtype=torch.long, device=modal.device)
        else:
            class_ids = None
        logits, _, _ = self.model(modal, boxmask, class_ids)
        return logits


def profile_model_complexity(model, input_shape, architecture, args):
    """
    Report model complexity.
    Parameters are exact. FLOPs are reported for the representative input
    shape. THOP internally returns multiply-accumulate counts; these are
    converted to FLOPs using the explicit convention:
        1 multiply-accumulate = 2 FLOPs
    """
    total_params = int(sum(parameter.numel() for parameter in model.parameters()))
    trainable_params = int(
        sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad)
    )
    parameter_bytes = int(
        sum(parameter.numel() * parameter.element_size() for parameter in model.parameters())
    )
    result = {
        "input_shape_nchw": (list(input_shape) if input_shape is not None else None),
        "total_parameters": total_params,
        "trainable_parameters": trainable_params,
        "parameters_million": total_params / 1e6,
        "parameter_memory_mb": parameter_bytes / (1024**2),
        "flops": None,
        "gflops": None,
        "flops_convention": "1 multiply-accumulate = 2 FLOPs",
        "profiler": None,
    }
    if not args.profile_complexity or input_shape is None:
        return result
    try:
        from thop import profile as thop_profile
    except ImportError:
        result["profiler"] = (
            "THOP not installed; parameter counts are available, but "
            "FLOPs/GFLOPs were skipped. Install with: pip install thop"
        )
        return result
    dummy_modal = torch.zeros(input_shape, dtype=torch.float32, device=args.device)
    dummy_box = torch.ones(
        (input_shape[0], 1, input_shape[2], input_shape[3]), dtype=torch.float32, device=args.device
    )
    wrapper = _ComplexityWrapper(model, architecture["use_class_conditioning"]).to(args.device)
    wrapper.eval()
    with torch.inference_mode():
        internal_multiply_accumulates, profiled_params = thop_profile(
            wrapper, inputs=(dummy_modal, dummy_box), verbose=False
        )
    # Research report uses FLOPs, not MACs.
    flops = 2.0 * float(internal_multiply_accumulates)
    result.update(
        {
            "flops": flops,
            "gflops": flops / 1e9,
            "profiled_parameters": int(profiled_params),
            "profiler": "THOP",
        }
    )
    return result


def print_complexity(complexity):
    print("\nModel complexity")
    print(f"Input shape (NCHW):   {complexity['input_shape_nchw']}")
    print(f"Parameters:           {complexity['total_parameters']:,}")
    print(f"Parameters (M):       {complexity['parameters_million']:.3f} M")
    print(f"Trainable parameters: {complexity['trainable_parameters']:,}")
    print(f"Parameter memory:     {complexity['parameter_memory_mb']:.2f} MB")
    if complexity.get("flops") is not None:
        print(f"FLOPs:                {complexity['flops']:,.0f}")
        print(f"GFLOPs:               {complexity['gflops']:.3f} G")
        print(f"FLOPs convention:     {complexity['flops_convention']}")
        print(f"Profiler:             {complexity['profiler']}")
    else:
        print(f"FLOPs/GFLOPs:         unavailable ({complexity.get('profiler')})")


def warmup_model(model, input_shape, architecture, args):
    if input_shape is None or args.warmup_runs <= 0:
        return
    warmup_shape = (int(args.instance_batch_size), input_shape[1], input_shape[2], input_shape[3])
    modal = torch.zeros(warmup_shape, dtype=torch.float32, device=args.device)
    boxmask = torch.ones(
        (warmup_shape[0], 1, warmup_shape[2], warmup_shape[3]), dtype=torch.float32, device=args.device
    )
    class_ids = (
        torch.zeros(warmup_shape[0], dtype=torch.long, device=args.device)
        if architecture["use_class_conditioning"]
        else None
    )
    with torch.inference_mode():
        for _ in range(int(args.warmup_runs)):
            with inference_autocast(args):
                model(modal, boxmask if args.use_bbox_prompt else torch.zeros_like(boxmask), class_ids)
    synchronize_device(args.device)


def color(class_id):
    palette = [
        (255, 0, 0),
        (0, 255, 0),
        (0, 0, 255),
        (255, 255, 0),
        (255, 0, 255),
        (0, 255, 255),
        (128, 0, 255),
        (255, 128, 0),
        (255, 255, 255),
        (128, 255, 0),
    ]
    return palette[int(class_id) % len(palette)]


def draw_boxes(image_rgb, records):
    output = np.asarray(image_rgb, dtype=np.uint8).copy()
    for index, record in enumerate(records):
        box = record["box"]
        rgb = color(record["source_class_id"])
        x1, y1, x2, y2 = map(int, box)
        cv2.rectangle(output, (x1, y1), (x2, y2), rgb, 2)
        label = f"{index}:{class_name(record['source_class_id'])}"
        cv2.putText(output, label, (x1, max(18, y1 - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, rgb, 1, cv2.LINE_AA)
    return output


def save_class_overlay(image_rgb, records, masks, output_path):
    output = image_rgb.astype(np.float32).copy()
    for record, mask in zip(records, masks):
        if mask is None:
            continue
        mask = np.asarray(mask, dtype=bool)
        if not mask.any():
            continue
        overlay_color = np.asarray(color(record["source_class_id"]), dtype=np.float32)
        output[mask] = 0.55 * output[mask] + 0.45 * overlay_color
    output = draw_boxes(np.clip(output, 0, 255).astype(np.uint8), records)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(output).save(output_path)


def save_comparison_overlay(image_rgb, records, predictions, targets, output_path):
    prediction_union = np.zeros(image_rgb.shape[:2], dtype=bool)
    target_union = np.zeros(image_rgb.shape[:2], dtype=bool)
    for prediction in predictions:
        prediction_union |= np.asarray(prediction, dtype=bool)
    for target in targets:
        if target is not None:
            target_union |= np.asarray(target, dtype=bool)
    tp = prediction_union & target_union
    fp = prediction_union & ~target_union
    fn = ~prediction_union & target_union
    output = image_rgb.astype(np.float32).copy()
    output[tp] = 0.45 * output[tp] + 0.55 * np.asarray((255, 255, 0), dtype=np.float32)
    output[fp] = 0.45 * output[fp] + 0.55 * np.asarray((255, 0, 0), dtype=np.float32)
    output[fn] = 0.45 * output[fn] + 0.55 * np.asarray((0, 255, 0), dtype=np.float32)
    output = draw_boxes(np.clip(output, 0, 255).astype(np.uint8), records)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(output).save(output_path)


def display_class_name(class_id, class_mode, checkpoint):
    if class_mode == "binary":
        return "Generic_crack"
    names = checkpoint.get("class_names") or checkpoint.get("config", {}).get("class_names") or CLASS_NAMES
    return str(names[class_id]) if 0 <= class_id < len(names) else f"class_{class_id}"


def summarize_rows(rows):
    summaries = []
    groups = [("all", rows)]
    class_ids = sorted({int(row["class_id"]) for row in rows})
    groups.extend(
        (str(class_id), [row for row in rows if int(row["class_id"]) == class_id]) for class_id in class_ids
    )
    for group_id, group_rows in groups:
        if not group_rows:
            continue
        summaries.append(
            {
                "class_id": "all" if group_id == "all" else int(group_id),
                "class_name": "all" if group_id == "all" else group_rows[0]["class_name"],
                "instances": len(group_rows),
                "dice": float(np.mean([float(row["dice"]) for row in group_rows])),
                "iou": float(np.mean([float(row["iou"]) for row in group_rows])),
                "precision": float(np.mean([float(row["precision"]) for row in group_rows])),
                "recall": float(np.mean([float(row["recall"]) for row in group_rows])),
                "f1": float(np.mean([float(row["f1"]) for row in group_rows])),
                "bf": float(np.mean([float(row["bf"]) for row in group_rows])),
            }
        )
    return summaries


def write_csv(path, rows):
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def print_class_table(summaries):
    if not summaries:
        return
    print("\nMacro-mean results")
    print(
        f"{'class_name':<22} {'instances':>9} {'dice':>9} {'iou':>9} {'precision':>11} {'recall':>9}"
        f" {'f1':>9} {'bf':>9}"
    )
    for row in summaries:
        print(
            f"{row['class_name']:<22} {row['instances']:>9d} {row['dice']:>9.4f} {row['iou']:>9.4f}"
            f" {row['precision']:>11.4f} {row['recall']:>9.4f} {row['f1']:>9.4f} {row['bf']:>9.4f}"
        )


def summarize_full_image_rows(rows):
    if not rows:
        return None
    return {
        "images": len(rows),
        "dice": float(np.mean([float(row["dice"]) for row in rows])),
        "iou": float(np.mean([float(row["iou"]) for row in rows])),
        "precision": float(np.mean([float(row["precision"]) for row in rows])),
        "recall": float(np.mean([float(row["recall"]) for row in rows])),
        "f1": float(np.mean([float(row["f1"]) for row in rows])),
        "bf": float(np.mean([float(row["bf"]) for row in rows])),
    }


def main():
    args = parse_args()
    for directory in (args.images, args.boxes):
        if not directory.exists():
            raise FileNotFoundError(directory)
    args.opening_kernel = validate_morphology_kernel(args.opening_kernel, "--opening_kernel")
    args.closing_kernel = validate_morphology_kernel(args.closing_kernel, "--closing_kernel")
    if args.min_component_area < 0 or args.thin_min_component_area < 0:
        raise ValueError("Component-area thresholds must be non-negative.")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    mask_dir = args.output_dir / "instance_masks"
    prediction_overlay_dir = args.output_dir / "prediction_overlays"
    gt_overlay_dir = args.output_dir / "gt_overlays"
    comparison_overlay_dir = args.output_dir / "comparison_overlays"
    for directory in (mask_dir, prediction_overlay_dir):
        directory.mkdir(parents=True, exist_ok=True)
    if not args.no_gt:
        gt_overlay_dir.mkdir(parents=True, exist_ok=True)
        comparison_overlay_dir.mkdir(parents=True, exist_ok=True)
    if args.no_gt:
        args.masks = None
        args.polygons = None
        print("GT mode: disabled; metrics, GT overlays, and comparison overlays will be skipped.")
    elif args.masks is None and args.polygons is None:
        raise ValueError(
            "Provide --masks or --polygons for evaluation, or use --no_gt for prediction-only inference."
        )
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    state_dict, source_key = checkpoint_state(checkpoint, args.weights)
    architecture = infer_architecture(checkpoint, state_dict, args)
    resolve_runtime_settings(args, architecture, checkpoint)
    print("Checkpoint:", args.checkpoint)
    print("State:", source_key)
    print("Architecture:", architecture)
    model = UncertaintyFusionUNet(**architecture).to(args.device)
    model.load_state_dict(state_dict, strict=True)
    model.eval()
    images = list_images(args.images)
    if args.max_images is not None:
        images = images[: args.max_images]
    input_shape = representative_input_shape(images, args, architecture)
    complexity = profile_model_complexity(model, input_shape, architecture, args)
    print_complexity(complexity)
    # Warm-up is excluded from the reported timing.
    warmup_model(model, input_shape, architecture, args)
    if torch.device(args.device).type == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
    instance_rows = []
    full_image_rows = []
    processed_images = 0
    total_instances = 0
    evaluated_instances = 0
    evaluated_images = 0
    model_forward_seconds = 0.0
    forward_calls = 0
    forward_instances = 0
    synchronize_device(args.device)
    pipeline_start = time.perf_counter()
    with torch.inference_mode():
        for image_path in tqdm(images, desc="Inference"):
            box_path = args.boxes / f"{image_path.stem}.txt"
            if not box_path.exists():
                print(f"[skip] Missing bbox: {box_path}")
                continue
            intensity_rgb = load_rgb(image_path)
            original_h, original_w = intensity_rgb.shape[:2]
            range_rgb = None
            if args.range_dir is not None:
                range_path = find_file(args.range_dir, image_path.stem, suffix=args.range_suffix)
                if range_path is None:
                    print(f"[skip] Missing range for {image_path.name}")
                    continue
                range_rgb = load_rgb(range_path)
            records = parse_yolo_boxes(box_path, original_w, original_h, args.class_mode)
            if not records:
                continue
            modal_np, meta = preprocess(intensity_rgb, range_rgb, args, architecture["channels_per_modality"])
            modal = torch.from_numpy(modal_np).unsqueeze(0).to(args.device, dtype=torch.float32)
            grouped_gt, full_gt, annotation_path, polygon_count = load_gt(
                image_path.stem, records, original_w, original_h, args
            )
            # Predict every prompted bbox first.
            predictions = []
            for start in range(0, len(records), args.instance_batch_size):
                chunk = records[start : start + args.instance_batch_size]
                model_boxes = []
                for record in chunk:
                    if args.preprocess_mode == "resize":
                        model_box = scale_box(
                            record["box"], original_w, original_h, meta["model_w"], meta["model_h"]
                        )
                    else:
                        model_box = record["box"]
                    model_boxes.append(model_box)
                box_np = np.stack(
                    [make_box_mask(meta["model_h"], meta["model_w"], box) for box in model_boxes], axis=0
                )[:, None]
                box_tensor = torch.from_numpy(box_np).to(args.device, dtype=torch.float32)
                modal_batch = modal.expand(len(chunk), -1, -1, -1)
                if architecture["use_class_conditioning"]:
                    class_tensor = torch.tensor(
                        [record["model_class_id"] for record in chunk], device=args.device, dtype=torch.long
                    )
                else:
                    class_tensor = None
                synchronize_device(args.device)
                forward_start = time.perf_counter()
                with inference_autocast(args):
                    model_box = box_tensor if args.use_bbox_prompt else torch.zeros_like(box_tensor)
                    logits, _, _ = model(modal_batch, model_box, class_tensor)
                synchronize_device(args.device)
                model_forward_seconds += time.perf_counter() - forward_start
                forward_calls += 1
                forward_instances += len(chunk)
                probabilities = torch.sigmoid(logits[:, 0]).float().cpu().numpy()
                for record, probability in zip(chunk, probabilities):
                    if args.preprocess_mode == "resize":
                        probability = cv2.resize(
                            probability, (original_w, original_h), interpolation=cv2.INTER_LINEAR
                        )
                    else:
                        probability = probability[:original_h, :original_w]
                    prediction = probability >= args.threshold
                    if args.clip_to_box:
                        prediction &= make_box_mask(original_h, original_w, record["box"]).astype(bool)
                    # Optional legacy/class-aware cleanup remains OFF by default.
                    if args.postprocess:
                        prediction = postprocess_prediction(
                            prediction, record["source_class_id"], args.class_mode, record["box"], args
                        )
                    predictions.append(prediction.astype(bool))
        
            if args.global_noise_cleanup:
                predictions = clean_global_prediction_masks(
                    predictions, min_area=args.global_min_area, min_extent=args.global_min_extent
                )
            # Save and score only AFTER global cleanup so exported masks,
            # instance metrics, full-image metrics, and overlays all agree.
            total_instances += len(predictions)
            for index, (record, prediction) in enumerate(zip(records, predictions)):
                name = f"{image_path.stem}_box{index:03d}_c{record['source_class_id']}"
                cv2.imwrite(str(mask_dir / f"{name}.png"), prediction.astype(np.uint8) * 255)
                gt = grouped_gt[index]
                if gt is None:
                    continue
                target = gt["mask"]
                result = metrics(prediction, target, boundary_tolerance=args.boundary_tolerance)
                evaluated_instances += 1
                metric_class_id = 0 if args.class_mode == "binary" else int(record["source_class_id"])
                instance_rows.append(
                    {
                        "image": image_path.name,
                        "box_index": index,
                        "class_id": metric_class_id,
                        "class_name": display_class_name(metric_class_id, args.class_mode, checkpoint),
                        "gt_box_iou": float(gt["box_iou"]),
                        "gt_polygons": int(gt["num_polygons"]),
                        **result,
                    }
                )
            target_masks = [gt["mask"] if gt is not None else None for gt in grouped_gt]
            if full_gt is not None:
                full_prediction = np.zeros((original_h, original_w), dtype=bool)
                for prediction in predictions:
                    full_prediction |= np.asarray(prediction, dtype=bool)
                full_result = metrics(full_prediction, full_gt, boundary_tolerance=args.boundary_tolerance)
                full_image_rows.append(
                    {
                        "image": image_path.name,
                        "boxes": len(records),
                        "polygons": polygon_count,
                        **full_result,
                    }
                )
                evaluated_images += 1
            processed_images += 1
            if not args.no_overlays:
                save_class_overlay(
                    intensity_rgb, records, predictions, prediction_overlay_dir / f"{image_path.stem}.png"
                )
                if full_gt is not None:
                    save_class_overlay(
                        intensity_rgb, records, target_masks, gt_overlay_dir / f"{image_path.stem}.png"
                    )
                    save_comparison_overlay(
                        intensity_rgb,
                        records,
                        predictions,
                        target_masks,
                        comparison_overlay_dir / f"{image_path.stem}.png",
                    )
    synchronize_device(args.device)
    total_pipeline_seconds = time.perf_counter() - pipeline_start
    if torch.device(args.device).type == "cuda":
        peak_gpu_memory_gb = torch.cuda.max_memory_allocated() / (1024**3)
    else:
        peak_gpu_memory_gb = None
    avg_forward_ms = 1000.0 * model_forward_seconds / forward_instances if forward_instances else None
    model_instance_fps = forward_instances / model_forward_seconds if model_forward_seconds > 0 else None
    avg_pipeline_seconds_per_image = total_pipeline_seconds / processed_images if processed_images else None
    pipeline_image_fps = processed_images / total_pipeline_seconds if total_pipeline_seconds > 0 else None
    timing = {
        "warmup_runs": int(args.warmup_runs),
        "forward_calls": int(forward_calls),
        "forward_instances": int(forward_instances),
        "instance_batch_size": int(args.instance_batch_size),
        "total_model_forward_seconds": float(model_forward_seconds),
        "model_latency_ms_per_prompted_instance": (
            float(avg_forward_ms) if avg_forward_ms is not None else None
        ),
        "model_instance_fps": (float(model_instance_fps) if model_instance_fps is not None else None),
        "total_inference_time_seconds": float(total_pipeline_seconds),
        "end_to_end_latency_seconds_per_image": (
            float(avg_pipeline_seconds_per_image) if avg_pipeline_seconds_per_image is not None else None
        ),
        "end_to_end_image_fps": (float(pipeline_image_fps) if pipeline_image_fps is not None else None),
        "peak_gpu_memory_gb": (float(peak_gpu_memory_gb) if peak_gpu_memory_gb is not None else None),
        "total_inference_time_includes": (
            "image/range loading, preprocessing, bbox parsing, model forwards, "
            "thresholding, postprocessing, metrics, mask writing, and overlays"
        ),
        "model_latency_excludes": (
            "preprocessing, sigmoid/thresholding, postprocessing, metrics, disk I/O, and overlays"
        ),
    }
    class_summaries = summarize_rows(instance_rows)
    overall = class_summaries[0] if class_summaries else None
    full_image_summary = summarize_full_image_rows(full_image_rows)
    # Keep only one compact aggregate CSV.
    if class_summaries:
        write_csv(args.output_dir / "class_macro_metrics.csv", class_summaries)
    print("\nSummary")
    print(f"Images:              {processed_images}")
    print(f"Instances:           {total_instances}")
    print(f"Evaluated instances: {evaluated_instances}")
    print(f"Evaluated images:    {evaluated_images}")
    print("\nInference efficiency")
    print(f"Total inference time:       {total_pipeline_seconds:.3f} s")
    print(f"Total model forward time:   {model_forward_seconds:.3f} s")
    if avg_forward_ms is not None:
        print(f"Model latency:              {avg_forward_ms:.3f} ms / prompted instance")
    if avg_pipeline_seconds_per_image is not None:
        print(f"End-to-end latency:         {avg_pipeline_seconds_per_image * 1000.0:.3f} ms / image")
    if model_instance_fps is not None:
        print(f"Model throughput:           {model_instance_fps:.3f} prompted instances/s")
    if pipeline_image_fps is not None:
        print(f"End-to-end throughput:      {pipeline_image_fps:.3f} images/s")
    if peak_gpu_memory_gb is not None:
        print(f"Peak GPU memory:            {peak_gpu_memory_gb:.3f} GB")
    if full_image_summary is not None:
        print("\nFull-image macro-mean metrics")
        print(f"Macro Dice:      {full_image_summary['dice']:.6f}")
        print(f"Macro IoU:       {full_image_summary['iou']:.6f}")
        print(f"Macro Precision: {full_image_summary['precision']:.6f}")
        print(f"Macro Recall:    {full_image_summary['recall']:.6f}")
        print(f"Macro F1:        {full_image_summary['f1']:.6f}")
        print(f"Macro BF:        {full_image_summary['bf']:.6f}")
    if overall is not None:
        print("\nPrompted-instance macro-mean metrics")
        print(f"Macro Dice:      {overall['dice']:.6f}")
        print(f"Macro IoU:       {overall['iou']:.6f}")
        print(f"Macro Precision: {overall['precision']:.6f}")
        print(f"Macro Recall:    {overall['recall']:.6f}")
        print(f"Macro F1:        {overall['f1']:.6f}")
        print(f"Macro BF:        {overall['bf']:.6f}")
        print_class_table(class_summaries)
    else:
        print("No ground-truth masks were evaluated.")
    if class_summaries:
        print("Class macro CSV:", args.output_dir / "class_macro_metrics.csv")
    print("Prediction overlays:", prediction_overlay_dir)
    if not args.no_gt:
        print("GT overlays:", gt_overlay_dir)
        print("Comparison overlays:", comparison_overlay_dir)


if __name__ == "__main__":
    main()
