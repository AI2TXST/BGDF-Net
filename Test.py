"""General box-conditioned mask inference and evaluation.

The evaluator supports three learned-class routing behaviors:

1. Binary checkpoints use their single foreground class automatically.
2. Direct routing uses each source annotation class ID as the corresponding
   learned model class ID.
3. Grouped routing uses the editable CUSTOM_CLASS_ROUTES block below. Each
   custom source class can use one learned class directly, or average every
   learned class in the configured thin or broad group. 
4. Public ACP routing maps the four released categories to their exact ACP
   class-prompt groups, using the original nine-class checkpoint.


"""

import argparse
import csv
import time
import contextlib
from pathlib import Path
import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from tqdm import tqdm
import torch
from model import CLASS_NAMES, UncertaintyFusionUNet

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}

# Public annotation IDs and their exact original ACP model class prompts.
PUBLIC_ACP_CLASSES = {
    1: ("Crack", (0, 3, 4, 6, 7)),
    2: ("Joint", (1,)),
    3: ("Sealed crack", (2, 5)),
    4: ("Material loss", (8,)),
}


# CUSTOM DATASET CONFIGURATION
"""
Edit only this section when using --routing_mode grouped.

CUSTOM_CLASS_NAMES maps the class IDs stored in custom YOLO box/polygon files
to display names used in overlays and metric tables.

CUSTOM_CLASS_ROUTES assigns each custom source class one of three route types:
    integer learned class ID -> one direct prediction, with no averaging
    "thin"                   -> average all THIN_LEARNED_CLASS_IDS
    "broad"                  -> average all BROAD_LEARNED_CLASS_IDS

This allows one custom dataset to mix classes that directly match learned
classes with unseen classes that require thin/broad learned-class groups.

Example:
    CUSTOM_CLASS_NAMES = {0: "Class A", 1: "Class B", 2: "Class C"}
    CUSTOM_CLASS_ROUTES = {0: 3, 1: "thin", 2: "broad"}

Binary checkpoints ignore these dictionaries. Direct routing also ignores them
and uses each source class ID as the learned model class ID.
"""

THIN_LEARNED_CLASS_IDS = (0, 1, 3, 4, 6, 7)
BROAD_LEARNED_CLASS_IDS = (2, 5, 8)

CUSTOM_CLASS_NAMES = {}
CUSTOM_CLASS_ROUTES = {}


# END CUSTOM DATASET CONFIGURATION


def parse_args():
    parser = argparse.ArgumentParser(
        description="Run box-conditioned mask inference and evaluation."
    )
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--images", type=Path, required=True, help="Test intensity/image directory.")
    parser.add_argument(
        "--range",
        dest="range_dir",
        type=Path,
        default=None,
        help="Optional aligned range/RGB second-modality directory.",
    )
    parser.add_argument("--boxes", type=Path, required=True, help="YOLO bbox TXT directory.")
    parser.add_argument(
        "--dataset_mode", choices=["auto", "general", "acp_public"], default="auto",
        help="Dataset handling. 'auto' selects acp_public with --regions, otherwise general.",
    )
    parser.add_argument(
        "--regions", type=Path, default=None,
        help="Public ACP NPZ directory: masks (N,H,W), category_ids (N,) with IDs 1--4.",
    )
    parser.add_argument(
        "--box_id_base", type=int, choices=(0, 1), default=1,
        help="Public ACP bbox IDs: 1 for IDs 1--4 (default), 0 for IDs 0--3. Public mode only.",
    )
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
    parser.add_argument(
        "--routing_mode",
        choices=["direct", "grouped"],
        default="direct",
        help=(
            "Learned-class routing for multiclass checkpoints. 'direct' uses each source "
            "class ID as the learned class ID; 'grouped' uses the editable custom routes. "
            "Binary checkpoints use their single class automatically."
        ),
    )
    parser.add_argument("--modality", choices=["both", "intensity", "range"], default="both")
    parser.add_argument(
        "--preprocess_mode",
        choices=["auto", "resize", "pad", "dynamic_pad"],
        default="auto",
        help=(
            "Input preprocessing. 'auto' uses checkpoint metadata when available, "
            "otherwise dynamic_pad; --target_size alone selects resize."
        ),
    )
    parser.add_argument(
        "--target_size",
        type=int,
        default=None,
        help="Optional square resize size. Images remain at native resolution when omitted.",
    )
    parser.add_argument(
        "--pad_multiple", type=int, default=None,
        help="Dynamic padding multiple; default from checkpoint or 16.",
    )
    parser.add_argument(
        "--preprocess_dataset", default=None,
        help="Dataset name in checkpoint preprocessing profiles (for multi-dataset checkpoints).",
    )
    parser.add_argument(
        "--channel_mode",
        choices=["auto", "rgb", "grayscale_repeat"],
        default="auto",
        help="Input conversion. 'auto' uses checkpoint metadata when available; "
             "three-channel checkpoints alone cannot distinguish RGB from repeated grayscale.",
    )
    parser.add_argument(
        "--threshold",
        type=float,
        default=None,
        help="Prediction threshold. Default: checkpoint metadata, otherwise 0.5.",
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
            "Apply image-level connected-component cleanup. "
            "Default: checkpoint metadata, otherwise enabled."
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
        help="Inference precision. 'auto' uses checkpoint metadata; BF16 requires CUDA support.",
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
        help="Maximum number of box-class conditions per model forward.",
    )
    parser.add_argument(
        "--clip_to_box",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Clip predictions to prompt boxes. Default: checkpoint metadata, otherwise disabled.",
    )
    parser.add_argument("--invert_mask", action="store_true")
    parser.add_argument("--output_dir", type=Path, required=True)
    parser.add_argument("--no_overlays", action="store_true")
    parser.add_argument(
        "--overlay_labels", choices=["names", "legend", "ids", "none"], default="names",
        help="White class names (default), a legend, numeric labels, or no labels.",
    )
    parser.add_argument(
        "--overlay_legend", action=argparse.BooleanOptionalAction, default=None,
        help="Append a legend; default disabled, except with --overlay_labels legend.",
    )
    parser.add_argument(
        "--overlay_boxes", action=argparse.BooleanOptionalAction, default=True,
        help="Show every prompt box, including overlapping boxes.",
    )
    parser.add_argument(
        "--overlay_font_size", type=int, default=20,
        help="Overlay/legend font size in native-image pixels (default: 20).",
    )
    parser.add_argument(
        "--overlay_line_width", type=int, default=None,
        help="Box line width in native-image pixels; default scales with image width.",
    )
    parser.add_argument(
        "--overlay_alpha", type=float, default=0.45,
        help="Class-mask opacity in visualizations only (default: 0.45).",
    )
    parser.add_argument("--max_images", type=int, default=None)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    return parser.parse_args()


def resolve_dataset_settings(args):
    """Select the public NPZ mode without changing existing general commands."""
    if args.dataset_mode == "auto":
        args.dataset_mode = "acp_public" if args.regions is not None else "general"
    if args.dataset_mode == "general" and args.regions is not None:
        raise ValueError("--regions requires --dataset_mode acp_public or auto.")
    if args.dataset_mode == "acp_public" and not args.no_gt:
        if args.regions is None:
            raise ValueError("Public ACP evaluation requires --regions, or --no_gt for prediction only.")
        if args.masks is not None or args.polygons is not None:
            raise ValueError("Public ACP evaluation uses --regions; omit --masks and --polygons.")
        if args.invert_mask:
            raise ValueError("--invert_mask applies to raster masks, not public ACP region NPZ files.")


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
    elif args.preprocess_mode == "pad":
        model_h = model_w = args.target_size
        if original_h > model_h or original_w > model_w:
            raise ValueError(
                f"Input shape {(original_h, original_w)} exceeds fixed pad target "
                f"{(model_h, model_w)}."
            )
    else:
        raise ValueError(f"Unsupported preprocess mode: {args.preprocess_mode}")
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
        semantic_class_id = 0 if class_mode == "binary" else class_id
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
                "semantic_class_id": semantic_class_id,
                "box": [x1, y1, x2, y2],
            }
        )
    return records


def parse_dataset_boxes(path, width, height, args):
    """Preserve general parsing; normalize public boxes to canonical NPZ IDs 1--4."""
    if args.dataset_mode != "acp_public":
        return parse_yolo_boxes(path, width, height, args.class_mode)
    records = parse_yolo_boxes(path, width, height, "multiclass")
    for record in records:
        raw_id = int(record["source_class_id"])
        class_id = raw_id + 1 - args.box_id_base
        if class_id not in PUBLIC_ACP_CLASSES:
            raise ValueError(
                f"{path}: expected box IDs {args.box_id_base} through {args.box_id_base + 3}, "
                f"found {raw_id}. Check --box_id_base."
            )
        record["source_class_id"] = class_id
        record["semantic_class_id"] = class_id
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
    """Build one box-conditioned target per record without exclusive assignment."""
    grouped = [None] * len(records)
    polygons_by_class = {}
    for polygon_index, polygon in enumerate(polygons):
        polygon_class = 0 if class_mode == "binary" else int(polygon["class_id"])
        polygons_by_class.setdefault(polygon_class, []).append(
            (polygon_index, np.asarray(polygon["mask"], dtype=bool))
        )

    for box_index, record in enumerate(records):
        box_class = 0 if class_mode == "binary" else int(record["source_class_id"])
        x1, y1, x2, y2 = map(int, record["box"])
        union_mask = np.zeros((height, width), dtype=bool)
        polygon_indices = []

        for polygon_index, polygon_mask in polygons_by_class.get(box_class, []):
            overlap = polygon_mask[y1 : y2 + 1, x1 : x2 + 1]
            if not overlap.any():
                continue
            union_mask[y1 : y2 + 1, x1 : x2 + 1] |= overlap
            polygon_indices.append(polygon_index)

        if not polygon_indices:
            continue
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


def load_public_regions(path, records, width, height):
    """Load the released four-class NPZ format and match same-class box overlaps."""
    with np.load(path, allow_pickle=False) as data:
        masks = data["masks"]
        category_ids = data["category_ids"]
    if masks.ndim != 3 or masks.shape[1:] != (height, width) or category_ids.shape != (len(masks),):
        raise ValueError(f"{path}: expected masks (N, {height}, {width}) and category_ids (N,).")
    if not np.isin(category_ids, tuple(PUBLIC_ACP_CLASSES)).all():
        raise ValueError(f"{path}: expected public category IDs 1 through 4.")
    regions = []
    full_gt = np.zeros((height, width), dtype=bool)
    for region, category_id in zip(masks, category_ids):
        mask = np.asarray(region, dtype=bool)
        ys, xs = np.nonzero(mask)
        if not xs.size:
            continue
        regions.append({
            "class_id": int(category_id), "mask": mask,
            "box": [int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())],
        })
        full_gt |= mask
    grouped = group_polygons_by_boxes(regions, records, height, width, "multiclass")
    return grouped, full_gt, len(regions)


def load_gt(image_stem, records, width, height, args):
    if args.no_gt:
        return [None] * len(records), None, None, 0
    if getattr(args, "regions", None) is not None:
        region_path = args.regions / f"{image_stem}.npz"
        grouped, full_gt, region_count = load_public_regions(region_path, records, width, height)
        return grouped, full_gt, str(region_path), region_count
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


def resolve_learned_class_route(source_class_id, architecture, args):
    """Resolve learned class IDs and reduction for one source annotation class.

    Binary models return their single foreground class. Direct routing returns
    the matching learned class ID. Grouped routing reads CUSTOM_CLASS_ROUTES:
    an integer selects one learned class without averaging, while "thin" or
    "broad" selects and averages the corresponding learned-class group.
    """
    source_class_id = int(source_class_id)

    if getattr(args, "dataset_mode", "general") == "acp_public":
        if (args.class_mode == "binary" or not architecture["use_class_conditioning"] or
                int(architecture["num_classes"]) < 9):
            raise ValueError("Public ACP routing requires a class-conditioned ACP checkpoint with IDs 0--8.")
        if source_class_id not in PUBLIC_ACP_CLASSES:
            raise ValueError(f"Public ACP class ID must be 1--4; got {source_class_id}.")
        name, prompt_ids = PUBLIC_ACP_CLASSES[source_class_id]
        group = "thin" if source_class_id in (1, 2) else "broad"
        return list(prompt_ids), "single" if len(prompt_ids) == 1 else "mean", group, name

    if args.class_mode == "binary" or not architecture["use_class_conditioning"]:
        return [0], "single", "thin", "foreground"

    if args.routing_mode == "direct":
        if not 0 <= source_class_id < int(architecture["num_classes"]):
            raise ValueError(
                f"Source class {source_class_id} is outside the checkpoint learned-class range "
                f"0-{int(architecture['num_classes']) - 1}. Use --routing_mode grouped "
                "and configure CUSTOM_CLASS_ROUTES for a custom dataset."
            )
        group = "thin" if source_class_id in THIN_LEARNED_CLASS_IDS else "broad"
        names = args.model_class_names
        name = str(names[source_class_id]) if source_class_id < len(names) else f"class_{source_class_id}"
        return [source_class_id], "single", group, name

    if source_class_id not in CUSTOM_CLASS_ROUTES:
        raise ValueError(
            f"Custom class {source_class_id} is missing from CUSTOM_CLASS_ROUTES. "
            "Add it to the custom dataset configuration at the top of this file."
        )
    route = CUSTOM_CLASS_ROUTES[source_class_id]
    if isinstance(route, bool):
        raise ValueError(
            f"Custom class {source_class_id} has invalid route {route!r}; "
            "use an integer learned class ID, 'thin', or 'broad'."
        )
    if isinstance(route, int):
        learned_class_ids = [int(route)]
        reduction = "single"
        group = "thin" if route in THIN_LEARNED_CLASS_IDS else "broad"
    else:
        group = str(route).strip().lower()
        if group == "thin":
            learned_class_ids = list(THIN_LEARNED_CLASS_IDS)
        elif group == "broad":
            learned_class_ids = list(BROAD_LEARNED_CLASS_IDS)
        else:
            raise ValueError(
                f"Custom class {source_class_id} has invalid route {route!r}; "
                "use an integer learned class ID, 'thin', or 'broad'."
            )
        reduction = "mean"
    invalid = [
        class_id
        for class_id in learned_class_ids
        if not 0 <= class_id < int(architecture["num_classes"])
    ]
    if invalid:
        raise ValueError(
            f"Configured learned class IDs {invalid} are outside the checkpoint range."
        )
    name = str(CUSTOM_CLASS_NAMES.get(source_class_id, f"class_{source_class_id}"))
    return learned_class_ids, reduction, group, name


def attach_learned_class_routes(records, architecture, args):
    """Attach the resolved learned-class route to every source box."""
    for record in records:
        learned_class_ids, reduction, group, name = resolve_learned_class_route(
            record["source_class_id"], architecture, args
        )
        record["learned_class_ids"] = learned_class_ids
        record["class_reduction"] = reduction
        record["structure_group"] = group
        record["display_name"] = name


def print_routing_configuration(architecture, args):
    if getattr(args, "dataset_mode", "general") == "acp_public":
        print("\nLearned-class routing\npublic ACP: canonical category ID -> ACP prompt(s)")
        for source_class_id in PUBLIC_ACP_CLASSES:
            ids, reduction, _, name = resolve_learned_class_route(source_class_id, architecture, args)
            print(f"{source_class_id}: {name} -> {ids} ({reduction})")
        return
    if args.class_mode == "binary" or not architecture["use_class_conditioning"]:
        print("\nLearned-class routing\nsingle foreground class")
        return
    if args.routing_mode == "direct":
        print("\nLearned-class routing\ndirect: source class ID -> matching learned class ID")
        return
    if not CUSTOM_CLASS_ROUTES:
        raise ValueError(
            "--routing_mode grouped requires CUSTOM_CLASS_ROUTES to be configured "
            "at the top of this file."
        )
    print("\nLearned-class routing")
    for source_class_id in sorted(CUSTOM_CLASS_ROUTES):
        learned_class_ids, reduction, group, name = resolve_learned_class_route(
            source_class_id, architecture, args
        )
        route_description = (
            f"direct learned class {learned_class_ids[0]}"
            if reduction == "single"
            else f"{group} learned classes {learned_class_ids} ({reduction})"
        )
        print(f"{source_class_id}: {name} -> {route_description}")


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


def postprocess_prediction(prediction, structure_group, box, args):
    prediction = prediction.astype(np.uint8)
    is_thin = structure_group == "thin"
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
    prefixes = ("module.", "model.", "student.")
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


def checkpoint_state(checkpoint):
    """Load the trained student/model state from the checkpoint."""
    if not isinstance(checkpoint, dict):
        raise TypeError("Checkpoint must be a dictionary.")
    for key in ("student_state_dict", "model_state_dict", "state_dict"):
        value = checkpoint.get(key)
        if isinstance(value, dict):
            return normalize_state_dict(value), key
    if any(key.endswith(".weight") for key in checkpoint):
        return normalize_state_dict(checkpoint), "raw_state_dict"
    raise KeyError(f"No student/model state dictionary. Available keys: {sorted(checkpoint)}")


def infer_architecture(checkpoint, state_dict, args):
    first = state_dict.get("i1.net.0.weight")
    if first is None:
        raise KeyError(
            "Missing i1.net.0.weight; checkpoint does not match UncertaintyFusionUNet."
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
        "use_atrous_context": any(key.startswith("context.branches.") for key in state_dict),
        "atrous_dilations": tuple(metadata.get("atrous_dilations", (1, 2, 4))),
        "channels_per_modality": int(metadata.get("channels_per_modality", first.shape[1])),
        "use_local_refinement": use_local_refinement,
        "use_bottleneck": any(key.startswith("bottleneck.net.") for key in state_dict),
    }


def checkpoint_preprocessing_profile(config, requested_dataset=None):
    """Read preprocessing metadata only; never import a dataset loader or JSON."""
    profiles = config.get("preprocessing_profiles") or {}
    if requested_dataset is not None:
        matches = [name for name in profiles if name.lower() == requested_dataset.lower()]
        if len(matches) != 1:
            raise ValueError(
                f"--preprocess_dataset {requested_dataset!r} not found in checkpoint "
                f"profiles: {sorted(profiles)}"
            )
        return profiles[matches[0]]
    if len(profiles) == 1:
        return next(iter(profiles.values()))
    if len(profiles) > 1:
        print("[preprocessing] Checkpoint includes multiple dataset profiles. "
              "Choose one with --preprocess_dataset NAME, or specify preprocessing flags explicitly.")
        return None
    return config.get("preprocessing") if isinstance(config.get("preprocessing"), dict) else None


def resolve_runtime_settings(args, architecture, checkpoint):
    config = checkpoint.get("config", {}) if isinstance(checkpoint.get("config"), dict) else {}
    profile = checkpoint_preprocessing_profile(config, args.preprocess_dataset)
    args.model_class_names = checkpoint.get("class_names") or config.get("class_names") or CLASS_NAMES
    channels = int(architecture["channels_per_modality"])
    num_classes = int(architecture["num_classes"])
    inferred_class_mode = "binary" if num_classes == 1 else "multiclass"
    inferred_channel_mode = "grayscale_repeat" if channels == 1 else "rgb"
    if args.class_mode == "auto":
        args.class_mode = inferred_class_mode
    elif args.class_mode != inferred_class_mode:
        raise ValueError(
            f"--class_mode={args.class_mode} conflicts with checkpoint "
            f"num_classes={num_classes} ({inferred_class_mode})."
        )
    # Explicit CLI settings override the checkpoint preprocessing profile.
    if args.preprocess_mode == "auto":
        args.preprocess_mode = (
            "resize" if args.target_size is not None else
            str(profile.get("preprocess_mode", "dynamic_pad")) if profile else "dynamic_pad"
        )
    if args.preprocess_mode in {"resize", "pad"}:
        if args.target_size is None and profile and profile.get("preprocess_mode") == args.preprocess_mode:
            args.target_size = profile.get("target_size")
        if args.target_size is None or int(args.target_size) <= 0:
            raise ValueError(f"--preprocess_mode {args.preprocess_mode} requires a positive --target_size.")
        args.target_size = int(args.target_size)
    elif args.preprocess_mode == "dynamic_pad":
        if args.target_size is not None:
            raise ValueError("--target_size cannot be combined with --preprocess_mode dynamic_pad.")
    else:
        raise ValueError(f"Unsupported preprocessing mode: {args.preprocess_mode}")
    if args.pad_multiple is None:
        args.pad_multiple = int(profile.get("pad_multiple", 16)) if profile else 16
    if args.channel_mode == "auto":
        if profile:
            args.channel_mode = str(profile.get("channel_mode", inferred_channel_mode))
        else:
            args.channel_mode = inferred_channel_mode
            if channels == 3:
                print("[preprocessing] Channel conversion was not recorded in this checkpoint. "
                      "Defaulting to RGB. If trained with repeated grayscale, "
                      "set --channel_mode grayscale_repeat explicitly.")
    # Both RGB and grayscale_repeat produce three-channel tensors. The latter
    # is valid for three-channel models, including ACP checkpoints.
    if channels == 1 and args.channel_mode != "grayscale_repeat":
        raise ValueError(
            "This checkpoint expects one grayscale channel per modality; "
            "use --channel_mode grayscale_repeat or auto."
        )
    # Use checkpoint metadata unless the value is explicitly overridden.
    if args.threshold is None:
        args.threshold = float(config.get("prediction_threshold", 0.5))
    if args.global_noise_cleanup is None:
        args.global_noise_cleanup = bool(config.get("global_noise_cleanup", True))
    if args.global_min_area is None:
        args.global_min_area = int(config.get("global_min_area", 180))
    if args.global_min_extent is None:
        args.global_min_extent = int(config.get("global_min_extent", 130))
    if args.precision == "auto":
        checkpoint_precision = str(config.get("training_precision", "")).lower()
        amp_dtype = str(config.get("amp_dtype", "")).lower()
        args.precision = (
            "bf16" if checkpoint_precision == "bf16" or amp_dtype in {"bf16", "bfloat16"} else "fp32"
        )
    args.use_range_input = bool(config.get("use_range_input", True))
    args.use_bbox_prompt = bool(config.get("use_bbox_prompt", True))
    if args.clip_to_box is None:
        args.clip_to_box = bool(config.get("use_bbox_eval_clip", False))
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
    if int(args.pad_multiple) <= 0:
        raise ValueError("--pad_multiple must be positive.")
    settings = {
        "dataset_mode": getattr(args, "dataset_mode", "general"),
        "class_mode": args.class_mode,
        "routing_mode": ("acp_public" if getattr(args, "dataset_mode", "general") == "acp_public"
                         else "single" if args.class_mode == "binary" else args.routing_mode),
        "preprocess_mode": args.preprocess_mode,
        "input_size": (
            f"{args.target_size}x{args.target_size}"
            if args.preprocess_mode in {"resize", "pad"}
            else "native"
        ),
        "channel_mode": args.channel_mode,
        "threshold": args.threshold,
        "precision": args.precision,
        "instance_batch_size": args.instance_batch_size,
        "use_range_input": args.use_range_input,
        "use_bbox_prompt": args.use_bbox_prompt,
        "clip_to_box": args.clip_to_box,
        "global_noise_cleanup": args.global_noise_cleanup,
        "global_min_area": args.global_min_area,
        "global_min_extent": args.global_min_extent,
    }
    if args.preprocess_mode == "dynamic_pad":
        settings["pad_multiple"] = args.pad_multiple
    print("\nInference settings")
    for name, value in settings.items():
        print(f"{name}: {value}")


def inference_autocast(args):
    """Use BF16 autocast only when requested on CUDA."""
    if torch.device(args.device).type == "cuda" and args.precision == "bf16":
        return torch.amp.autocast("cuda", dtype=torch.bfloat16)
    return contextlib.nullcontext()


def synchronize_device(device):
    if torch.device(device).type == "cuda":
        torch.cuda.synchronize()


def representative_input_shape(images, args, architecture):
    """Return an NCHW input shape for model warm-up."""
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
    # Preserve the existing nine ACP colors; add distinct colors for larger
    # source taxonomies (e.g. 15 JCP classes). Modify based on preference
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
        (0, 128, 255),
        (255, 96, 144),
        (0, 160, 128),
        (160, 96, 48),
        (144, 160, 208),
        (224, 160, 224),
        (128, 128, 0),
        (0, 160, 192),
        (192, 96, 0),
        (160, 160, 160),
    ]
    class_id = int(class_id)
    if 0 <= class_id < len(palette):
        return palette[class_id]
    # Stable colors for arbitrary custom source IDs, without palette wraparound.
    import colorsys
    return tuple(round(255 * x) for x in colorsys.hsv_to_rgb((class_id * 0.61803398875) % 1, 0.7, 0.95))


def overlay_style(width, args=None):
    font_size = getattr(args, "overlay_font_size", None)
    line_width = getattr(args, "overlay_line_width", None)
    labels = getattr(args, "overlay_labels", "names")
    legend = getattr(args, "overlay_legend", None)
    return {
        "font_size": int(font_size or 20),
        "line_width": int(line_width or max(1, round(width / 650))),
        "labels": labels,
        "legend": labels == "legend" if legend is None else bool(legend),
        "boxes": getattr(args, "overlay_boxes", True),
        "alpha": getattr(args, "overlay_alpha", 0.45),
    }


def overlay_font(size, bold=False):
    # Pillow/OS font lookup works on Linux, Windows, and macOS. Pillow's own
    # scalable default font is the final fallback; no new dependency is needed.
    names = (
        ("DejaVuSans-Bold.ttf", "arialbd.ttf", "/System/Library/Fonts/Supplemental/Arial Bold.ttf")
        if bold else ()
    ) + ("DejaVuSans.ttf", "Arial.ttf", "arial.ttf", "/System/Library/Fonts/Supplemental/Arial.ttf")
    for name in names:
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            pass
    try:
        return ImageFont.load_default(size=size)
    except TypeError:
        return ImageFont.load_default()


def class_legend_entries(records):
    names = {}
    for record in records:
        class_id = int(record["source_class_id"])
        name = str(record.get("display_name", f"class_{class_id}"))
        names[class_id] = " ".join(name.replace("_", " ").split())
    return [(color(class_id), f"{class_id}: {names[class_id]}") for class_id in sorted(names)]


def wrap_overlay_text(text, font, max_width):
    # Wrap long custom names even if they contain no spaces; never shrink text.
    lines, line = [], ""
    for word in text.split():
        candidate = f"{line} {word}".strip()
        if font.getlength(candidate) <= max_width:
            line = candidate
            continue
        if line:
            lines.append(line)
        line = ""
        for char in word:
            if line and font.getlength(line + char) > max_width:
                lines.append(line)
                line = ""
            line += char
    if line:
        lines.append(line)
    return lines or [""]


def make_overlay_legend(entries, width, font_size):
    """Pack full names into a white footer without clipping or overlapping."""
    font = overlay_font(font_size)
    pad = max(6, round(font_size * 0.4))
    swatch = max(10, round(font_size * 0.7))
    line_h = sum(font.getmetrics()) + max(2, round(font_size * 0.15))
    width = max(int(width), 2 * pad + swatch + pad + font_size * 2)
    max_text_width = width - 3 * pad - swatch
    x, y, row_h = pad, pad, 0
    layout = []
    for rgb, label in entries:
        lines = wrap_overlay_text(label, font, max_text_width)
        item_w = swatch + pad + max(round(font.getlength(line)) for line in lines)
        item_h = max(swatch, line_h * len(lines))
        if x > pad and x + item_w > width - pad:
            x, y, row_h = pad, y + row_h + pad, 0
        layout.append((x, y, rgb, lines))
        x += item_w + 2 * pad
        row_h = max(row_h, item_h)
    legend = Image.new("RGB", (width, y + row_h + pad), "white")
    draw = ImageDraw.Draw(legend)
    draw.line((0, 0, width, 0), fill=(205, 205, 205), width=1)
    for x, y, rgb, lines in layout:
        sy = y + max(0, (line_h - swatch) // 2)
        draw.rectangle((x, sy, x + swatch, sy + swatch), fill=rgb, outline=(45, 45, 45), width=1)
        for row, line in enumerate(lines):
            draw.text((x + swatch + pad, y + row * line_h), line, font=font, fill=(20, 20, 20))
    return legend


def overlay_display_name(record):
    """Short image labels only; leave source names, routes, and metric rows intact."""
    name = str(record.get("display_name", f"Class {record['source_class_id']}"))
    name = " ".join(name.replace("_", " ").split())
    abbreviations = {
        "sealed transverse": "Sealed trans.",
        "sealed longitudinal": "Sealed long.",
        "sealed longitudial": "Sealed long.",  # Alternate spelling for class labels.
        "lane longitudinal": "Lane long.",
    }
    return abbreviations.get(name.casefold(), name)


def overlay_rects_intersect(first, second):
    """Intersection of half-open rectangles, including surrounding label padding."""
    return (first[0] < second[2] and first[2] > second[0] and
            first[1] < second[3] and first[3] > second[1])


def overlay_rect_overlap_area(first, second):
    return (max(0, min(first[2], second[2]) - max(first[0], second[0])) *
            max(0, min(first[3], second[3]) - max(first[1], second[1])))


def layout_class_names(records, image_size, font_size, line_width=None, label_mode="names"):
    """Always place one label per box, locally and within the original image.

    """
    width, height = image_size
    requested_size = max(1, int(font_size))
    lw = int(line_width or max(1, round(width / 650)))
    measure = ImageDraw.Draw(Image.new("RGB", (1, 1)))
    style_cache = {}

    def style(size):
        if size not in style_cache:
            style_cache[size] = (overlay_font(size, bold=True), max(1, round(size * 0.06)),
                                 max(1, round(size * 0.12)), max(3, round(size * 0.2)))
        return style_cache[size]

    names = [(str(int(r["source_class_id"])) if label_mode == "ids" else overlay_display_name(r))
             or f"Class {r['source_class_id']}" for r in records]

    def variants(index, size):
        font, stroke, pad, gap = style(size)
        max_width = max(1, width - 2 * (pad + stroke + 1))
        text = names[index]
        widths = [max_width]
        if len(text.split()) > 1:
            widest_word = int(max(font.getlength(word) for word in text.split()) + 0.999)
            natural_width = font.getlength(text)
            widths += [min(max_width, max(widest_word, round(natural_width * fraction)))
                       for fraction in (0.65, 0.45)]
        result, seen = [], set()
        for wrap_width in dict.fromkeys(widths):
            wrapped = "\n".join(wrap_overlay_text(text, font, wrap_width))
            if wrapped in seen:
                continue
            seen.add(wrapped)
            bounds = measure.multiline_textbbox((0, 0), wrapped, font=font,
                                                spacing=pad, stroke_width=stroke)
            w, h = bounds[2] - bounds[0] + 2 * pad, bounds[3] - bounds[1] + 2 * pad
            if w <= width and h <= height:
                result.append((index, wrapped, bounds, w, h, font, stroke, pad, size, gap))
        return result

    boxes = [tuple(map(int, record["box"])) for record in records]
    clearance = (lw + 3) // 2 + 2
    guards = [(x1 - clearance, y1 - clearance, x2 + clearance + 1, y2 + clearance + 1)
              for x1, y1, x2, y2 in boxes]
    base = []
    for index in range(len(records)):
        size = requested_size
        options = variants(index, size)
        while not options and size > 1:
            size -= 1
            options = variants(index, size)
        if not options:
            raise ValueError("Image is too small to render the class label within its boundaries.")
        base.append(options[0])

    def is_large(spec):
        index, _, _, w, h, _, _, _, _, gap = spec
        x1, y1, x2, y2 = boxes[index]
        bw, bh, inset = x2 - x1 + 1, y2 - y1 + 1, gap + lw + 3
        return (bw >= w + 2 * inset + 2 and bh >= 2 * h + 2 * inset + 2 and
                bw * bh >= max(0.05 * width * height, 6 * w * h))

    occupied, placed = [], []
    for initial in sorted(base, key=lambda spec: (is_large(spec), -spec[3], spec[0])):
        index = initial[0]
        x1, y1, x2, y2 = boxes[index]
        peers = [guard for other, guard in enumerate(guards) if other != index]
        min_size = min(initial[8], max(12, round(initial[8] * 0.60)))
        sizes = list(dict.fromkeys([initial[8]] +
                     [max(min_size, round(initial[8] * f)) for f in (0.9, 0.8, 0.7, 0.6)]))
        fallback = []
        chosen = None
        for size in sizes:
            for spec in variants(index, size):
                _, text, bounds, w, h, font, stroke, pad, actual_size, gap = spec
                inset = gap + lw + 3
                expanded = (x1 - inset, y1 - inset, x2 + inset + 1, y2 + inset + 1)

                def samples(start, end):
                    if end < start:
                        return []
                    return sorted({start, end, (start + end) // 2,
                                   *range(start, end + 1, max(4, actual_size // 2))})

                inside = [(x, y) for y in (y1 + inset + 1, y2 - h - inset)
                          for x in (x1 + inset + 1, x2 - w - inset, (x1 + x2 - w) // 2)]
                inside += [(x, y) for y in (y1 + inset + 1, y2 - h - inset)
                           for x in samples(x1 + inset + 1, x2 - w - inset)]
                inside += [(x, y) for x in (x1 + inset + 1, x2 - w - inset)
                           for y in samples(y1 + inset + 1, y2 - h - inset)]
                outside = [(x, y) for y in (y1 - h - inset - 1, y2 + inset + 1)
                           for x in (x1, x2 - w + 1, (x1 + x2 - w) // 2)]
                outside += [(x, y) for x in (x1 - w - inset - 1, x2 + inset + 1)
                            for y in (y1, y2 - h + 1, (y1 + y2 - h) // 2)]
                overlap_x = max(1, min(w, x2 - x1 + 1) // 3)
                overlap_y = max(1, min(h, y2 - y1 + 1) // 3)
                outside += [(x, y) for y in (y1 - h - inset - 1, y2 + inset + 1)
                            for x in samples(x1 - w + overlap_x, x2 - overlap_x + 1)]
                outside += [(x, y) for x in (x1 - w - inset - 1, x2 + inset + 1)
                            for y in samples(y1 - h + overlap_y, y2 - overlap_y + 1)]

                def bounded(points):
                    return list(dict.fromkeys((max(0, min(round(x), width - w)),
                                               max(0, min(round(y), height - h))) for x, y in points))

                def rect(point):
                    return (point[0], point[1], point[0] + w, point[1] + h)

                def fits_inside(point):
                    x, y = point
                    return (x >= x1 + inset + 1 and y >= y1 + inset + 1 and
                            x + w <= x2 - inset and y + h <= y2 - inset and
                            min(x - x1, y - y1, x2 + 1 - x - w, y2 + 1 - y - h) <= inset + 2)

                def near(point):
                    x, y, right, bottom = rect(point)
                    if x >= x1 and y >= y1 and right <= x2 + 1 and bottom <= y2 + 1:
                        distance = min(x - x1, y - y1, x2 + 1 - right, y2 + 1 - bottom)
                        return distance <= inset + 2
                    dx = max(x1 - right, x - x2 - 1, 0)
                    dy = max(y1 - bottom, y - y2 - 1, 0)
                    return dx * dx + dy * dy <= (inset + 2) ** 2

                def fits_outside(point):
                    return not overlay_rects_intersect(rect(point), expanded) and near(point)

                preferred = fits_inside if is_large(spec) else fits_outside
                raw = bounded(inside if is_large(spec) else outside)
                candidates = [point for point in raw if preferred(point)]
                for point in candidates:
                    r = rect(point)
                    if not any(overlay_rects_intersect(r, other) for other in peers + occupied):
                        chosen = (spec, point)
                        break
                if chosen is not None:
                    break
                # Retain local alternatives for an unavoidable conflict. Larger
                # fonts win ties; smaller text is used when it reduces overlap.
                alternatives = candidates or [p for p in bounded(raw + inside + outside) if near(p)]
                if not alternatives:
                    alternatives = bounded([(x1, y1)])
                for point in alternatives:
                    r = rect(point)
                    area = max(1, w * h)
                    score = (sum(overlay_rect_overlap_area(r, other) for other in occupied) / area,
                             sum(overlay_rect_overlap_area(r, other) for other in peers) / area,
                             0 if preferred(point) else 1,
                             initial[8] - actual_size)
                    fallback.append((score, spec, point))
            if chosen is not None:
                break
        if chosen is None:
            _, spec, point = min(fallback, key=lambda item: item[0])
            chosen = (spec, point)
        spec, (x, y) = chosen
        _, text, bounds, w, h, font, stroke, pad, _, gap = spec
        occupied.append((x - gap, y - gap, x + w + gap, y + h + gap))
        placed.append((index, text, bounds, x, y, w, h, font, stroke, pad))
    font, stroke, pad, _ = style(requested_size)
    return font, stroke, pad, placed, image_size, (0, 0)


def draw_class_names(image_rgb, records, font_size, neutral=False, line_width=None,
                     label_mode="names", report_context=None):
    image = Image.fromarray(image_rgb).copy()
    _, _, _, labels, _, _ = layout_class_names(records, image.size, font_size, line_width, label_mode)
    draw = ImageDraw.Draw(image)
    for index, text, bounds, x, y, w, h, font, stroke, pad in labels:
        x1, y1, x2, y2 = map(int, records[index]["box"])
        if x >= x1 and y >= y1 and x + w <= x2 + 1 and y + h <= y2 + 1:
            continue
        cx, cy = x + w / 2, y + h / 2
        target = (max(x1, min(round(cx), x2)), max(y1, min(round(cy), y2)))
        start = (max(x, min(target[0], x + w)), max(y, min(target[1], y + h)))
        rgb = (245, 245, 245) if neutral else color(records[index]["source_class_id"])
        draw.line((start, target), fill=(15, 15, 15), width=stroke + 2)
        draw.line((start, target), fill=rgb, width=max(1, stroke - 1))
    for index, text, bounds, x, y, w, h, font, stroke, pad in labels:
        draw.multiline_text((x + pad - bounds[0], y + pad - bounds[1]), text,
                            font=font, fill="white", spacing=pad,
                            stroke_width=stroke, stroke_fill=(10, 10, 10))
    return np.asarray(image)


def draw_boxes(image_rgb, records, args=None, neutral=False, report_context=None):
    """Original-size overlays: inset labels for large boxes, outside for small."""
    output = np.asarray(image_rgb, dtype=np.uint8).copy()
    height, width = output.shape[:2]
    style = overlay_style(width, args)
    if not style["boxes"]:
        return output
    lw = style["line_width"]
    for record in records:
        x1, y1, x2, y2 = map(int, record["box"])
        rgb = (245, 245, 245) if neutral else color(record["source_class_id"])
        cv2.rectangle(output, (x1, y1), (x2, y2), (25, 25, 25), lw + 2, cv2.LINE_AA)
        cv2.rectangle(output, (x1, y1), (x2, y2), rgb, lw, cv2.LINE_AA)
    if style["labels"] in ("names", "ids") and records:
        return draw_class_names(output, records, style["font_size"], neutral, lw,
                                style["labels"], report_context)
    return output


def save_overlay_image(image_rgb, records, output_path, args=None, comparison=False):
    style = overlay_style(image_rgb.shape[1], args)
    image = Image.fromarray(draw_boxes(image_rgb, records, args, neutral=comparison,
                                      report_context=output_path))
    if style["legend"]:
        entries = (
            [((255, 255, 0), "Overlap (TP)"), ((255, 0, 0), "Prediction only (FP)"),
             ((0, 255, 0), "GT only (FN)")]
            if comparison else class_legend_entries(records)
        )
        if comparison and style["labels"] == "ids" and style["boxes"]:
            entries += class_legend_entries(records)
        legend = make_overlay_legend(entries, image.width, style["font_size"])
        canvas = Image.new("RGB", (max(image.width, legend.width), image.height + legend.height), "white")
        canvas.paste(image, (0, 0))
        canvas.paste(legend, (0, image.height))
        image = canvas
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    image.save(output_path, dpi=(600, 600))


def save_class_overlay(image_rgb, records, masks, output_path, args=None):
    output = image_rgb.astype(np.float32).copy()
    alpha = overlay_style(image_rgb.shape[1], args)["alpha"]
    for record, mask in zip(records, masks):
        if mask is None:
            continue
        mask = np.asarray(mask, dtype=bool)
        if not mask.any():
            continue
        overlay_color = np.asarray(color(record["source_class_id"]), dtype=np.float32)
        output[mask] = (1 - alpha) * output[mask] + alpha * overlay_color
    save_overlay_image(np.clip(output, 0, 255).astype(np.uint8), records, output_path, args)


def mask_to_yolo_polygon_lines(mask, class_id):
    """Convert one binary prediction mask to YOLO-segmentation rows."""
    mask = np.asarray(mask, dtype=np.uint8)
    height, width = mask.shape
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    lines = []
    for contour in contours:
        points = contour.reshape(-1, 2)
        if len(points) < 3:
            continue
        coordinates = []
        for x, y in points:
            coordinates.extend(
                [f"{float(x) / width:.6f}", f"{float(y) / height:.6f}"]
            )
        lines.append(" ".join([str(int(class_id)), *coordinates]))
    return lines


def save_predicted_polygons(records, predictions, output_path):
    """Save all predicted instances in one YOLO polygon TXT file."""
    lines = []
    for record, prediction in zip(records, predictions):
        lines.extend(
            mask_to_yolo_polygon_lines(prediction, record["source_class_id"])
        )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")


def save_comparison_overlay(image_rgb, records, predictions, targets, output_path, args=None):
    """Foreground agreement, pooled across classes (same definition as before)."""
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
    save_overlay_image(
        np.clip(output, 0, 255).astype(np.uint8), records, output_path, args, comparison=True
    )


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
    resolve_dataset_settings(args)
    for option in ("overlay_font_size", "overlay_line_width"):
        value = getattr(args, option)
        if value is not None and value <= 0:
            raise ValueError(f"--{option} must be positive.")
    if not 0.0 <= args.overlay_alpha <= 1.0:
        raise ValueError("--overlay_alpha must be in [0, 1].")
    for directory in (args.images, args.boxes):
        if not directory.exists():
            raise FileNotFoundError(directory)
    if args.regions is not None and not args.no_gt and not args.regions.is_dir():
        raise FileNotFoundError(f"Public ACP --regions directory does not exist: {args.regions}")
    args.opening_kernel = validate_morphology_kernel(args.opening_kernel, "--opening_kernel")
    args.closing_kernel = validate_morphology_kernel(args.closing_kernel, "--closing_kernel")
    if args.min_component_area < 0 or args.thin_min_component_area < 0:
        raise ValueError("Component-area thresholds must be non-negative.")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    predicted_polygon_dir = args.output_dir / "predicted_polygons"
    prediction_overlay_dir = args.output_dir / "prediction_overlays"
    gt_overlay_dir = args.output_dir / "gt_overlays"
    comparison_overlay_dir = args.output_dir / "comparison_overlays"
    overlay_records = {}
    for directory in (predicted_polygon_dir, prediction_overlay_dir):
        directory.mkdir(parents=True, exist_ok=True)
    if not args.no_gt:
        gt_overlay_dir.mkdir(parents=True, exist_ok=True)
        comparison_overlay_dir.mkdir(parents=True, exist_ok=True)
    if args.no_gt:
        args.masks = None
        args.polygons = None
        args.regions = None
        print("GT mode: disabled; metrics, GT overlays, and comparison overlays will be skipped.")
    elif args.masks is None and args.polygons is None and args.regions is None:
        raise ValueError(
            "Provide --masks, --polygons, or public ACP --regions for evaluation; "
            "use --no_gt for prediction-only inference."
        )
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    state_dict, source_key = checkpoint_state(checkpoint)
    architecture = infer_architecture(checkpoint, state_dict, args)
    resolve_runtime_settings(args, architecture, checkpoint)
    print_routing_configuration(architecture, args)
    print("Checkpoint:", args.checkpoint)
    print("State:", source_key)
    model = UncertaintyFusionUNet(**architecture).to(args.device)
    model.load_state_dict(state_dict, strict=True)
    model.eval()
    images = list_images(args.images)
    if args.max_images is not None:
        images = images[: args.max_images]
    input_shape = representative_input_shape(images, args, architecture)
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
            records = parse_dataset_boxes(box_path, original_w, original_h, args)
            if not records:
                continue
            attach_learned_class_routes(records, architecture, args)
            modal_np, meta = preprocess(intensity_rgb, range_rgb, args, architecture["channels_per_modality"])
            modal = torch.from_numpy(modal_np).unsqueeze(0).to(args.device, dtype=torch.float32)
            grouped_gt, full_gt, annotation_path, polygon_count = load_gt(
                image_path.stem, records, original_w, original_h, args
            )
            # Predict every box with its resolved learned-class route.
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
                condition_probabilities = [[] for _ in chunk]
                max_conditions = max(len(record["learned_class_ids"]) for record in chunk)

                for condition_index in range(max_conditions):
                    active = [
                        index
                        for index, record in enumerate(chunk)
                        if condition_index < len(record["learned_class_ids"])
                    ]
                    modal_batch = modal.expand(len(active), -1, -1, -1)
                    active_boxes = box_tensor[active]
                    if architecture["use_class_conditioning"]:
                        class_tensor = torch.tensor(
                            [chunk[index]["learned_class_ids"][condition_index] for index in active],
                            device=args.device,
                            dtype=torch.long,
                        )
                    else:
                        class_tensor = None
                    synchronize_device(args.device)
                    forward_start = time.perf_counter()
                    with inference_autocast(args):
                        model_box = active_boxes if args.use_bbox_prompt else torch.zeros_like(active_boxes)
                        logits, _ = model(modal_batch, model_box, class_tensor)
                    synchronize_device(args.device)
                    model_forward_seconds += time.perf_counter() - forward_start
                    forward_calls += 1
                    forward_instances += len(active)
                    probabilities = torch.sigmoid(logits[:, 0]).float().cpu().numpy()
                    for local_index, probability in zip(active, probabilities):
                        condition_probabilities[local_index].append(probability)

                for record, probability_list in zip(chunk, condition_probabilities):
                    probability_stack = np.stack(probability_list, axis=0)
                    if record["class_reduction"] == "single":
                        probability = probability_stack[0]
                    elif record["class_reduction"] == "mean":
                        probability = probability_stack.mean(axis=0)
                    else:
                        raise ValueError(
                            f"Unsupported learned-class reduction: {record['class_reduction']}"
                        )
                    if args.preprocess_mode == "resize":
                        probability = cv2.resize(
                            probability, (original_w, original_h), interpolation=cv2.INTER_LINEAR
                        )
                    else:
                        probability = probability[:original_h, :original_w]
                    prediction = probability >= args.threshold
                    if args.clip_to_box:
                        prediction &= make_box_mask(original_h, original_w, record["box"]).astype(bool)
                    # Optional structure-aware cleanup is disabled by default.
                    if args.postprocess:
                        prediction = postprocess_prediction(
                            prediction, record["structure_group"], record["box"], args
                        )
                    predictions.append(prediction.astype(bool))

            if args.global_noise_cleanup:
                predictions = clean_global_prediction_masks(
                    predictions, min_area=args.global_min_area, min_extent=args.global_min_extent
                )
            # Save and score only AFTER global cleanup so exported polygons,
            # instance metrics, full-image metrics, and overlays all agree.
            total_instances += len(predictions)
            save_predicted_polygons(
                records,
                predictions,
                predicted_polygon_dir / f"{image_path.stem}.txt",
            )
            for index, (record, prediction) in enumerate(zip(records, predictions)):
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
                        "class_name": record["display_name"],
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
                for record in records:
                    overlay_records.setdefault(int(record["source_class_id"]), record)
                save_class_overlay(
                    intensity_rgb, records, predictions, prediction_overlay_dir / f"{image_path.stem}.png", args
                )
                if full_gt is not None:
                    save_class_overlay(
                        intensity_rgb, records, target_masks, gt_overlay_dir / f"{image_path.stem}.png", args
                    )
                    save_comparison_overlay(
                        intensity_rgb,
                        records,
                        predictions,
                        target_masks,
                        comparison_overlay_dir / f"{image_path.stem}.png",
                        args,
                    )
    synchronize_device(args.device)
    total_pipeline_seconds = time.perf_counter() - pipeline_start
    if overlay_records:
        # Export once for a single shared legend under a multi-panel paper figure.
        legend_style = overlay_style(1536, args)
        legend = make_overlay_legend(
            class_legend_entries(overlay_records.values()), 1536, legend_style["font_size"]
        )
        legend.save(args.output_dir / "class_legend.png", dpi=(600, 600))
        if not args.no_gt:
            make_overlay_legend(
                [((255, 255, 0), "Overlap (TP)"), ((255, 0, 0), "Prediction only (FP)"),
                 ((0, 255, 0), "GT only (FN)")], 1536, legend_style["font_size"]
            ).save(args.output_dir / "comparison_legend.png", dpi=(600, 600))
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
    print("Predicted polygons:", predicted_polygon_dir)
    if overlay_records:
        print("Shared class legend:", args.output_dir / "class_legend.png")
    if not args.no_gt:
        print("GT overlays:", gt_overlay_dir)
        print("Comparison overlays:", comparison_overlay_dir)


if __name__ == "__main__":
    main()
