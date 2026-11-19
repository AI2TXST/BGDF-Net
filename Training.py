import argparse
import math
import os
import random
import shutil
import zipfile
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from datasets import (
    build_gt_instances,
    discover_dataset_items,
    parse_box_records,
    resolve_multiclass_classes,
    resolve_selected_dataset_modes,
)

import model as model_config
from model import UncertaintyFusionUNet
from PIL import Image
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler
from tqdm import tqdm

try:
    from transformers import Sam3Model, Sam3Processor

    HAS_SAM3 = True
except Exception:
    HAS_SAM3 = False
    Sam3Model = None
    Sam3Processor = None

SEED = 42
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)
device = "cuda" if torch.cuda.is_available() else "cpu"
if torch.cuda.is_available():
    torch.backends.cudnn.benchmark = True
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")


def seed_worker(worker_id):
    """Deterministic and CPU-efficient DataLoader worker initialization."""
    worker_seed = SEED + int(worker_id)
    random.seed(worker_seed)
    np.random.seed(worker_seed)
    torch.manual_seed(worker_seed)
    cv2.setNumThreads(0)


SAM3_LOCAL_DIR = Path("./models/sam3").resolve()
SPLIT_SEED = 42
USE_SAM3_PSEUDO = True
USE_POLYGON_GUIDANCE = True
INCLUDE_GUIDANCE_SOURCE = True
USE_BBOX_PROMPT = True
USE_BBOX_LOSSES = True
USE_BBOX_EVAL_CLIP = True
ABLATION_NAME = "full"
EPOCHS = 200
BATCH_SIZE = 8
INSTANCE_MICROBATCH = 4
NUM_WORKERS = 4
BASE_LR = 2e-4
WEIGHT_DECAY = 1e-4
WARMUP_EPOCHS = 3
MIN_LR_RATIO = 0.05
GRAD_CLIP_NORM = 1.0
BASE_CHANNELS = 24
# Output paths are initialized in main().
OUT_DIR = None
PSEUDO_CACHE_DIR = None
BEST_CKPT_PATH = None
METRICS_CSV = None
DATASET_METRICS_CSV = None
BEST_OVERLAY_DIR = None
TEMP_OVERLAY_DIR = None
# Best inference checkpoint plus the latest full-state training checkpoint.
RESUME_TRAINING = False
RESUME_CKPT_PATH = None
LAST_CKPT_PATH = None
# SAM3 pseudo extraction
INSTANCE_THRESHOLD = 0.0
MASK_THRESHOLD = 0.5
CLIP_TO_BOX = True
MIN_PSEUDO_AREA = 8
# Loss maxima / schedules
SAM_LOSS_W_START = 1.00
SAM_LOSS_W_END = 0.45
# Dataset-wise runtime loss multipliers.
SAM_LOSS_SCALE = 1.0
GUIDANCE_LOSS_SCALE = 1.0
PSEUDO_INSIDE_NEGATIVE_WEIGHT = 1.75
# Dataset-sensitive schedule controls.
TOPOLOGY_START_EPOCH = 3
POLYGON_SHAPE_GUIDANCE_W = 0.60
POLYGON_SAM_AUX_SCALE = 0.20
OUTSIDE_BOX_W = 0.25
PROJECTION_W_THIN = 0.015
PROJECTION_W_BROAD = 0.05
CLDICE_W_MAX = 0.35
BOUNDARY_UNCERTAINTY_WIDTH = 4
LOW_CONF_WEIGHT = 0.05
HIGH_CONF_WEIGHT = 1.00
PRED_THRESHOLD = 0.5
# Model switches
USE_RANGE_INPUT = True
USE_ATROUS_CONTEXT = True
USE_BOTTLENECK = True
USE_LOCAL_REFINEMENT = False
ATROUS_DILATIONS = (1, 2, 4)
TRAIN_PRECISION = "bf16"
# Dataset reweighting is used only when requested for multi-dataset training.
DATASET_SAMPLING = "modality_aware"
EFFECTIVE_DATASET_SAMPLING = DATASET_SAMPLING
MULTIMODAL_SAMPLING_WEIGHT = 2.0
# Lightweight class conditioning.
USE_CLASS_CONDITIONING = True
NUM_CLASSES = len(model_config.CLASS_NAMES)
BINARY_ONLY_EXPERIMENT = False
HAS_MULTICLASS_DATA = True
SINGLE_CHANNEL_MODALITIES = False


def runtime_class_name(class_id):
    if BINARY_ONLY_EXPERIMENT:
        return "Generic_crack"
    return model_config.class_name(class_id)


def semantic_class_id(class_id):
    """
    Binary-only experiments use model class ID 0 while retaining the original
    Generic_crack semantic ID for prompts and class-specific losses.
    """
    if BINARY_ONLY_EXPERIMENT:
        return model_config.GENERIC_CRACK_CLASS_ID
    return int(class_id)


# Class balancing
USE_CLASS_WEIGHTS = True
EFFECTIVE_BETA = 0.99
CLASS_WEIGHT_POWER = 0.65
MIN_CLASS_WEIGHT = 0.55
MAX_CLASS_WEIGHT = 2.50
CLASS_PARAMETER_LR_MULTIPLIER = 3.0
# Visualization
SAVE_BEST_OVERLAYS = True
NUM_VIS_SAMPLES = 500
EVAL_INSTANCE_BATCH = 8
# Global connected-component cleanup used only on thresholded validation/inference
# predictions. A component is removed only when BOTH its area and its maximum
# spatial extent are below these limits, preserving long thin crack structures.
GLOBAL_NOISE_CLEANUP = True
GLOBAL_MIN_AREA = 180
GLOBAL_MIN_EXTENT = 130
# Guidance exposure multiplier; 1 uses each guidance image once.
# This changes only training exposure; validation sets remains unchanged.
GUIDANCE_OVERSAMPLE_FACTOR = 1
# Photometric student augmentation
AUG_BRIGHTNESS = 0.18
AUG_CONTRAST = 0.25
AUG_GAMMA_MIN = 0.75
AUG_GAMMA_MAX = 1.35
AUG_NOISE_STD = 0.025
AUG_BLUR_PROB = 0.25
AUG_MODAL_DROPOUT_PROB = 0.10


def scale_to_uint8(array):
    if array is None:
        return None
    if array.dtype == np.uint8:
        return array
    array = array.astype(np.float32)
    finite = np.isfinite(array)
    if not finite.any():
        return np.zeros(array.shape, dtype=np.uint8)
    minimum = float(np.nanmin(array))
    maximum = float(np.nanmax(array))
    if maximum <= minimum + 1e-8:
        return np.zeros(array.shape, dtype=np.uint8)
    return ((array - minimum) / (maximum - minimum) * 255.0).clip(0, 255).astype(np.uint8)


def to_uint8_gray(array):
    array = scale_to_uint8(array)
    if array is None:
        return None
    if array.ndim == 3:
        if array.shape[2] == 4:
            array = cv2.cvtColor(array, cv2.COLOR_BGRA2GRAY)
        else:
            array = cv2.cvtColor(array, cv2.COLOR_BGR2GRAY)
    return array


def to_uint8_rgb(array):
    array = scale_to_uint8(array)
    if array is None:
        return None
    if array.ndim == 2:
        return np.repeat(array[..., None], 3, axis=2)
    if array.shape[2] == 4:
        return cv2.cvtColor(array, cv2.COLOR_BGRA2RGB)
    return cv2.cvtColor(array, cv2.COLOR_BGR2RGB)


def load_gray(path):
    raw = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if raw is None:
        return None
    return to_uint8_gray(raw)


def load_rgb(path):
    raw = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if raw is None:
        return None
    return to_uint8_rgb(raw)


def rgb_to_gray(rgb):
    if rgb.ndim == 2:
        return rgb
    return cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)


def rgb_to_pil(rgb):
    return Image.fromarray(rgb, mode="RGB")


def pad_array_bottom_right(array, padded_h, padded_w, value=0.0):
    height, width = array.shape[:2]
    if array.ndim == 2:
        padding = ((0, padded_h - height), (0, padded_w - width))
    elif array.ndim == 3:
        padding = ((0, padded_h - height), (0, padded_w - width), (0, 0))
    else:
        raise ValueError(f"Unsupported shape: {array.shape}")
    return np.pad(array, padding, mode="constant", constant_values=value)


def apply_channel_mode(image_rgb, channel_mode):
    """
    Convert an RGB array to the requested model-compatible channel format.
    grayscale_repeat:
        Convert to one grayscale channel, then repeat it three times. This
        retains grayscale information exactly while keeping the original
        three-channel encoder unchanged.
    rgb:
        Keep the RGB image unchanged.
    """
    channel_mode = str(channel_mode).lower()
    if channel_mode == "rgb":
        return image_rgb
    if channel_mode == "grayscale_repeat":
        gray = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2GRAY)
        return np.repeat(gray[:, :, None], 3, axis=2)
    raise ValueError(f"Unsupported channel_mode: {channel_mode}")


def padded_dimension(size, multiple):
    return (int(size) + int(multiple) - 1) // int(multiple) * int(multiple)


def preprocess_modalities(
    intensity_rgb, range_rgb, preprocess_mode, target_size=640, pad_multiple=16, channel_mode="rgb"
):
    """
    Dataset-specific preprocessing.
    dynamic_pad:
        Preserve original geometry and channels. Pad later to the nearest
        multiple of pad_multiple.
    resize:
        Directly resize both modalities to target_size x target_size.
    """
    preprocess_mode = str(preprocess_mode).lower()
    pad_multiple = int(pad_multiple)
    if pad_multiple <= 0:
        raise ValueError("pad_multiple must be positive")
    if range_rgb is None:
        range_rgb = np.zeros_like(intensity_rgb)
    if range_rgb.shape[:2] != intensity_rgb.shape[:2]:
        range_rgb = cv2.resize(
            range_rgb, (intensity_rgb.shape[1], intensity_rgb.shape[0]), interpolation=cv2.INTER_LINEAR
        )
    intensity_rgb = apply_channel_mode(intensity_rgb, channel_mode)
    range_rgb = apply_channel_mode(range_rgb, channel_mode)
    if preprocess_mode == "resize":
        target_size = int(target_size)
        if target_size <= 0:
            raise ValueError("target_size must be positive")
        intensity_rgb = cv2.resize(intensity_rgb, (target_size, target_size), interpolation=cv2.INTER_LINEAR)
        range_rgb = cv2.resize(range_rgb, (target_size, target_size), interpolation=cv2.INTER_LINEAR)
    elif preprocess_mode == "pad":
        target_size = int(target_size)
        height, width = intensity_rgb.shape[:2]
        if height > target_size or width > target_size:
            raise ValueError(
                f"Input shape {(height, width)} exceeds fixed pad target {(target_size, target_size)}."
            )
    elif preprocess_mode == "dynamic_pad":
        # No resize and no padding here. make_modal_input() computes the
        # nearest valid size independently for each dataset geometry.
        pass
    else:
        raise ValueError(f"Unsupported preprocess_mode: {preprocess_mode}")
    return intensity_rgb, range_rgb


def make_modal_input(
    intensity_rgb, range_rgb=None, modality="both", preprocess_mode="resize", target_size=640, pad_multiple=16
):
    """
    Build either two single-channel modality planes or six RGB modality
    planes. A missing or disabled modality is represented by zeros.
    """
    if intensity_rgb.ndim != 3 or intensity_rgb.shape[2] != 3:
        raise ValueError("intensity_rgb must be HxWx3")
    if range_rgb is None:
        range_rgb = np.zeros_like(intensity_rgb)
    if range_rgb.ndim != 3 or range_rgb.shape[2] != 3:
        raise ValueError("range_rgb must be HxWx3")
    if range_rgb.shape[:2] != intensity_rgb.shape[:2]:
        raise ValueError("Intensity and range geometries must match.")
    preprocess_mode = str(preprocess_mode).lower()
    height, width = intensity_rgb.shape[:2]
    if preprocess_mode == "dynamic_pad":
        padded_height = padded_dimension(height, pad_multiple)
        padded_width = padded_dimension(width, pad_multiple)
    else:
        target_size = int(target_size)
        if height > target_size or width > target_size:
            raise ValueError(
                f"Input shape {(height, width)} exceeds fixed target {(target_size, target_size)}."
            )
        padded_height = target_size
        padded_width = target_size
    if SINGLE_CHANNEL_MODALITIES:
        intensity = rgb_to_gray(intensity_rgb).astype(np.float32) / 255.0
        range_image = rgb_to_gray(range_rgb).astype(np.float32) / 255.0
    else:
        intensity = intensity_rgb.astype(np.float32) / 255.0
        range_image = range_rgb.astype(np.float32) / 255.0
    if modality == "intensity":
        range_image.fill(0.0)
    elif modality == "range":
        intensity.fill(0.0)
    elif modality != "both":
        raise ValueError(f"Unsupported modality: {modality}")
    if not USE_RANGE_INPUT:
        range_image.fill(0.0)
    intensity = pad_array_bottom_right(intensity, padded_height, padded_width, 0.0)
    range_image = pad_array_bottom_right(range_image, padded_height, padded_width, 0.0)
    if SINGLE_CHANNEL_MODALITIES:
        modal = np.stack([intensity, range_image], axis=0).astype(np.float32)
    else:
        modal = np.concatenate([intensity.transpose(2, 0, 1), range_image.transpose(2, 0, 1)], axis=0).astype(
            np.float32
        )
    return modal, {
        "original_height": height,
        "original_width": width,
        "padded_height": padded_height,
        "padded_width": padded_width,
        "preprocess_mode": preprocess_mode,
        "target_size": (None if preprocess_mode == "dynamic_pad" else int(target_size)),
        "pad_multiple": int(pad_multiple),
        "single_channel_modalities": bool(SINGLE_CHANNEL_MODALITIES),
    }


def crop_padding(array, meta):
    return array[: meta["original_height"], : meta["original_width"]]


def yolo_bbox_line_to_xyxy(line, width, height):
    parts = line.strip().split()
    if len(parts) < 5:
        return None
    try:
        cls_id = int(float(parts[0]))
        cx, cy, bw, bh = map(float, parts[1:5])
    except ValueError:
        return None
    if not 0 <= cls_id < NUM_CLASSES:
        return None
    cx, cy, bw, bh = cx * width, cy * height, bw * width, bh * height
    x1 = int(round(cx - bw / 2))
    y1 = int(round(cy - bh / 2))
    x2 = int(round(cx + bw / 2))
    y2 = int(round(cy + bh / 2))
    x1 = int(np.clip(x1, 0, width - 1))
    x2 = int(np.clip(x2, 0, width - 1))
    y1 = int(np.clip(y1, 0, height - 1))
    y2 = int(np.clip(y2, 0, height - 1))
    return None if x2 <= x1 or y2 <= y1 else (cls_id, [x1, y1, x2, y2])


def mask_to_boxmask(height, width, box):
    x1, y1, x2, y2 = map(int, box)
    mask = np.zeros((height, width), np.float32)
    mask[y1 : y2 + 1, x1 : x2 + 1] = 1.0
    return mask


def clip_mask_to_box(mask, box):
    x1, y1, x2, y2 = map(int, box)
    output = np.zeros_like(mask, dtype=bool)
    output[y1 : y2 + 1, x1 : x2 + 1] = mask[y1 : y2 + 1, x1 : x2 + 1]
    return output


def polygon_line_to_mask_and_box(line, width, height):
    parts = line.strip().split()
    if len(parts) < 7:
        return None
    try:
        cls_id = int(float(parts[0]))
        coords = list(map(float, parts[1:]))
    except ValueError:
        return None
    # Polygon IDs are mapped by datasets.build_gt_instances after parsing.
    if cls_id < 0:
        return None
    if len(coords) % 2:
        coords = coords[:-1]
    points = []
    for k in range(0, len(coords), 2):
        points.append(
            [
                int(np.clip(round(coords[k] * width), 0, width - 1)),
                int(np.clip(round(coords[k + 1] * height), 0, height - 1)),
            ]
        )
    if len(points) < 3:
        return None
    points = np.asarray(points, np.int32)
    mask = np.zeros((height, width), np.uint8)
    cv2.fillPoly(mask, [points], 1)
    if mask.sum() == 0:
        return None
    return {
        "class_id": cls_id,
        "mask": mask.astype(bool),
        "box": [
            int(points[:, 0].min()),
            int(points[:, 1].min()),
            int(points[:, 0].max()),
            int(points[:, 1].max()),
        ],
    }


def read_polygon_instances(path, width, height):
    if not path.exists():
        return []
    output = []
    for line in path.read_text(errors="ignore").splitlines():
        item = polygon_line_to_mask_and_box(line, width, height)
        if item is not None:
            output.append(item)
    return output


def iou_xyxy(a, b):
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    inter = max(0, ix2 - ix1 + 1) * max(0, iy2 - iy1 + 1)
    aa = max(0, ax2 - ax1 + 1) * max(0, ay2 - ay1 + 1)
    bb = max(0, bx2 - bx1 + 1) * max(0, by2 - by1 + 1)
    return inter / max(1, aa + bb - inter)


def group_gt_polygons_by_boxes(gt_instances, box_records, height, width):
    """
    Assign each polygon to exactly one same-class bbox, then union every
    polygon assigned to that bbox into a single instance mask.
    This supports one bbox -> multiple disconnected polygons while preventing
    one polygon from being reused by multiple boxes. 
    """
    grouped = [None] * len(box_records)
    if not gt_instances or not box_records:
        return grouped
    assignments = defaultdict(list)
    for polygon_index, polygon in enumerate(gt_instances):
        polygon_mask = np.asarray(polygon["mask"], dtype=bool)
        polygon_area = int(polygon_mask.sum())
        if polygon_area <= 0:
            continue
        candidates = []
        for box_index, record in enumerate(box_records):
            if int(record["class_id"]) != int(polygon["class_id"]):
                continue
            box = record["box"]
            x1, y1, x2, y2 = map(int, box)
            intersection = int(polygon_mask[y1 : y2 + 1, x1 : x2 + 1].sum())
            if intersection <= 0:
                continue
            inside_fraction = intersection / max(1, polygon_area)
            bbox_iou = iou_xyxy(box, polygon["box"])
            candidates.append((inside_fraction, bbox_iou, intersection, -box_index, box_index))
        if not candidates:
            continue
        best_box_index = max(candidates)[-1]
        assignments[best_box_index].append(polygon_index)
    for box_index, polygon_indices in assignments.items():
        record = box_records[box_index]
        box = record["box"]
        union_mask = np.zeros((height, width), dtype=bool)
        for polygon_index in polygon_indices:
            union_mask |= np.asarray(gt_instances[polygon_index]["mask"], dtype=bool)
        union_mask &= mask_to_boxmask(height, width, box).astype(bool)
        if not union_mask.any():
            continue
        ys, xs = np.where(union_mask)
        union_box = [int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())]
        grouped[box_index] = {
            "class_id": int(record["class_id"]),
            "mask": union_mask,
            "box": union_box,
            "polygon_indices": polygon_indices,
            "num_polygons": len(polygon_indices),
            "box_iou": float(iou_xyxy(box, union_box)),
        }
    return grouped


# SAM3 CACHE
def pick_best_mask(results):
    masks = results.get("masks")
    if masks is None or len(masks) == 0:
        return None
    masks = masks.detach().cpu().numpy() if isinstance(masks, torch.Tensor) else np.asarray(masks)
    scores = results.get("scores")
    if scores is None:
        return masks[0].astype(bool)
    scores = scores.detach().cpu().numpy() if isinstance(scores, torch.Tensor) else np.asarray(scores)
    return masks[int(np.argmax(scores))].astype(bool)


def _to_numpy(value):
    if value is None:
        return None
    if isinstance(value, torch.Tensor):
        return value.detach().float().cpu().numpy()
    return np.asarray(value)


def _flatten_candidate_masks(masks):
    """Convert SAM3 postprocessed masks to a simple [N, H, W] array."""
    masks = _to_numpy(masks)
    if masks is None or masks.size == 0:
        return None
    masks = np.asarray(masks)
    while masks.ndim > 3 and masks.shape[0] == 1:
        masks = masks[0]
    if masks.ndim == 2:
        masks = masks[None]
    elif masks.ndim > 3:
        masks = masks.reshape(-1, masks.shape[-2], masks.shape[-1])
    if masks.ndim != 3:
        return None
    return masks.astype(bool)


def _flatten_candidate_scores(scores, number_of_masks):
    scores = _to_numpy(scores)
    if scores is None or np.asarray(scores).size == 0:
        return np.ones(number_of_masks, dtype=np.float32)
    scores = np.asarray(scores, dtype=np.float32).reshape(-1)
    if scores.size < number_of_masks:
        scores = np.pad(
            scores, (0, number_of_masks - scores.size), constant_values=float(scores.max(initial=1.0))
        )
    return scores[:number_of_masks]


def match_candidate_masks_to_boxes(candidate_masks, candidate_scores, boxes):

    """Use overlap to assign the correct SAM3 mask to each box, regardless of output order."""

    if candidate_masks is None or len(candidate_masks) == 0:
        return [None] * len(boxes)
    height, width = candidate_masks.shape[-2:]
    output = []
    for box in boxes:
        boxmask = mask_to_boxmask(height, width, box).astype(bool)
        box_area = max(1, int(boxmask.sum()))
        best_index = None
        best_value = -1.0
        for index, mask in enumerate(candidate_masks):
            mask_area = max(1, int(mask.sum()))
            intersection = int((mask & boxmask).sum())
            if intersection == 0:
                continue
            inside_fraction = intersection / mask_area
            box_coverage = intersection / box_area
            score = float(candidate_scores[index])
            # Prefer a mask that lies inside and meaningfully covers this box.
            value = 0.60 * inside_fraction + 0.30 * box_coverage + 0.10 * score
            if value > best_value:
                best_value = value
                best_index = index
        output.append(None if best_index is None else candidate_masks[best_index].copy())
    return output


@torch.inference_mode()
def sam3_pseudo_masks_batched(model, processor, pil_img, prompt, boxes, height, width):
    """
    Run one SAM3 forward pass for all same-class boxes in one image.
    Returns one clipped float mask per requested box. 
    """
    if not boxes:
        return []
    inputs = processor(
        images=pil_img,
        text=prompt,
        input_boxes=[boxes],
        input_boxes_labels=[[1] * len(boxes)],
        return_tensors="pt",
    ).to(device)
    with torch.amp.autocast("cuda", dtype=torch.float16, enabled=(device == "cuda")):
        outputs = model(**inputs)
    result = processor.post_process_instance_segmentation(
        outputs,
        target_sizes=inputs["original_sizes"].tolist(),
        threshold=INSTANCE_THRESHOLD,
        mask_threshold=MASK_THRESHOLD,
    )[0]
    candidate_masks = _flatten_candidate_masks(result.get("masks"))
    if candidate_masks is None:
        return [np.zeros((height, width), np.float32) for _ in boxes]
    candidate_scores = _flatten_candidate_scores(result.get("scores"), len(candidate_masks))
    matched_masks = match_candidate_masks_to_boxes(candidate_masks, candidate_scores, boxes)
    output = []
    for mask, box in zip(matched_masks, boxes):
        if mask is None:
            output.append(np.zeros((height, width), np.float32))
            continue
        if CLIP_TO_BOX:
            mask = clip_mask_to_box(mask, box)
        output.append(mask.astype(np.float32))
    return output


def build_sam_targets_for_image(
    img_path, intensity_rgb, intensity_gray, box_records, model=None, processor=None
):
    """
    Load/generate all SAM3 targets for one image.
    Missing targets are grouped by class, so the image is processed once per
    class rather than once per bounding box. Existing cache entries are reused.
    """
    height, width = intensity_gray.shape
    expected_shape = (height, width)
    if not USE_SAM3_PSEUDO:
        zeros = np.zeros((height, width), np.float32)
        return [(zeros.copy(), zeros.copy()) for _ in box_records]
    results = {}
    missing_by_class = defaultdict(list)
    for record_index, record in enumerate(box_records):
        cls_id = int(record["class_id"])
        prompt_cls_id = int(record.get("prompt_class_id", cls_id))
        box = record["box"]
        cache_path = PSEUDO_CACHE_DIR / cache_name(img_path, cls_id, box)
        cached = load_existing_cache(cache_path, expected_shape)
        key = (record_index, cls_id, tuple(map(int, box)))
        if cached is not None:
            results[key] = cached
        else:
            missing_by_class[(cls_id, prompt_cls_id)].append((record_index, box, cache_path))
    if missing_by_class and (model is None or processor is None):
        first_group = next(iter(missing_by_class.values()))
        raise RuntimeError(
            "Missing SAM3 cache entries and no teacher is available. "
            f"First missing cache: {first_group[0][2]}"
        )
    pil_image = rgb_to_pil(intensity_rgb)
    for (cls_id, prompt_cls_id), group in missing_by_class.items():
        boxes = [entry[1] for entry in group]
        try:
            masks = sam3_pseudo_masks_batched(
                model=model,
                processor=processor,
                pil_img=pil_image,
                prompt=model_config.prompt_for_class(prompt_cls_id),
                boxes=boxes,
                height=height,
                width=width,
            )
        except Exception as error:
            print(
                "\n[SAM3 batch warning] Batched inference failed for "
                f"{Path(img_path).name}, class={runtime_class_name(cls_id)}, "
                f"prompt={model_config.prompt_for_class(prompt_cls_id)!r}, "
                f"boxes={len(boxes)}. Falling back to one box at a time. "
                f"Reason: {error}"
            )
            masks = [
                sam3_pseudo_mask(
                    model, processor, pil_image, model_config.prompt_for_class(prompt_cls_id), box, height, width
                )
                for box in boxes
            ]
        if len(masks) != len(group):
            raise RuntimeError(
                f"SAM3 returned {len(masks)} masks for {len(group)} boxes "
                f"in image {img_path}, class {runtime_class_name(cls_id)}."
            )
        for (record_index, box, cache_path), sam in zip(group, masks):
            boxmask = mask_to_boxmask(height, width, box)
            sam = np.asarray(sam, dtype=np.float32) * boxmask
            boundary_confidence = build_boundary_confidence(sam, boxmask)
            save_npz_atomic(
                cache_path,
                sam=sam.astype(np.float32),
                boundary_confidence=boundary_confidence.astype(np.float32),
            )
            key = (record_index, int(cls_id), tuple(map(int, box)))
            results[key] = (sam.astype(np.float32), boundary_confidence.astype(np.float32))
    ordered = []
    for record_index, record in enumerate(box_records):
        key = (record_index, int(record["class_id"]), tuple(map(int, record["box"])))
        ordered.append(results[key])
    return ordered


@torch.no_grad()
def sam3_pseudo_mask(model, processor, pil_img, prompt, box, height, width):
    inputs = processor(
        images=pil_img, text=prompt, input_boxes=[[box]], input_boxes_labels=[[1]], return_tensors="pt"
    ).to(device)
    outputs = model(**inputs)
    result = processor.post_process_instance_segmentation(
        outputs,
        target_sizes=inputs["original_sizes"].tolist(),
        threshold=INSTANCE_THRESHOLD,
        mask_threshold=MASK_THRESHOLD,
    )[0]
    mask = pick_best_mask(result)
    if mask is None:
        return np.zeros((height, width), np.float32)
    if CLIP_TO_BOX:
        mask = clip_mask_to_box(mask, box)
    return mask.astype(np.float32)


def build_boundary_confidence(binary_mask, boxmask):
    fg = (binary_mask > 0.5).astype(np.uint8)
    bg = (1 - fg).astype(np.uint8)
    d_fg = cv2.distanceTransform(fg, cv2.DIST_L2, 3)
    d_bg = cv2.distanceTransform(bg, cv2.DIST_L2, 3)
    distance = np.where(fg > 0, d_fg, d_bg)
    confidence = np.clip(distance / max(1.0, BOUNDARY_UNCERTAINTY_WIDTH), 0.0, 1.0)
    confidence = LOW_CONF_WEIGHT + (HIGH_CONF_WEIGHT - LOW_CONF_WEIGHT) * confidence
    return (confidence * boxmask).astype(np.float32)


def cache_name(img_path, cls_id, box):
    x1, y1, x2, y2 = map(int, box)
    return f"{Path(img_path).stem}_c{cls_id}_{x1}_{y1}_{x2}_{y2}.npz"


def save_npz_atomic(path, **arrays):
    path = Path(path)
    temporary = path.with_name(path.name + ".tmp.npz")
    try:
        np.savez_compressed(temporary, **arrays)
        with np.load(temporary, allow_pickle=False) as archive:
            if set(arrays) - set(archive.files):
                raise RuntimeError("Incomplete NPZ cache")
        os.replace(temporary, path)
    finally:
        if temporary.exists():
            temporary.unlink()


def load_existing_cache(path, expected_shape):
    path = Path(path)
    if not path.exists():
        return None
    try:
        with np.load(path, allow_pickle=False) as archive:
            required = {"sam", "boundary_confidence"}
            missing = required - set(archive.files)
            if missing:
                raise KeyError(sorted(missing))
            arrays = tuple(np.asarray(archive[key], np.float32) for key in ("sam", "boundary_confidence"))
        for array in arrays:
            if array.shape != expected_shape or not np.isfinite(array).all():
                raise ValueError(f"invalid shape/value: {array.shape}")
        return arrays
    except (zipfile.BadZipFile, EOFError, OSError, ValueError, KeyError):
        path.unlink(missing_ok=True)
        return None


# CLASS WEIGHTS
def count_boxes_per_class(items):
    counts = Counter()
    for item in items:
        intensity = load_gray(item["image_path"])
        if intensity is None:
            continue
        height, width = intensity.shape
        records = parse_box_records(item, width, height, yolo_bbox_line_to_xyxy)
        for record in records:
            counts[int(record["class_id"])] += 1
    return [counts.get(i, 0) for i in range(NUM_CLASSES)]


def make_class_weights(counts):
    """Compute class weights that emphasize rare classes while limiting extreme weights."""
    values = []
    for count in counts:
        count = max(1, int(count))
        effective = (1 - EFFECTIVE_BETA) / (1 - EFFECTIVE_BETA**count + 1e-6)
        values.append(effective)
    values = np.asarray(values, np.float32)
    values /= values.mean() + 1e-6
    values = np.power(values, CLASS_WEIGHT_POWER)
    values = np.clip(values, MIN_CLASS_WEIGHT, MAX_CLASS_WEIGHT)
    values /= values.mean() + 1e-6
    return values.astype(np.float32)


CLASS_WEIGHTS = np.ones(len(model_config.CLASS_NAMES), np.float32)


def class_weight_value(cls_id):
    return float(CLASS_WEIGHTS[int(cls_id)])


# DATASETS
class BoxStudentDataset(Dataset):
    def __init__(self, items, sam_teacher=None, sam_processor=None):
        self.items = list(items)
        self.sam_teacher = sam_teacher
        self.sam_processor = sam_processor

    def __len__(self):
        return len(self.items)

    def __getitem__(self, index):
        item = self.items[index]
        img_path = Path(item["image_path"])
        intensity_rgb = load_rgb(img_path)
        if intensity_rgb is None:
            return None
        range_rgb = (
            load_rgb(item["range_path"]) if item["range_path"] is not None else np.zeros_like(intensity_rgb)
        )
        if range_rgb is None:
            return None
        if range_rgb.shape[:2] != intensity_rgb.shape[:2]:
            range_rgb = cv2.resize(
                range_rgb, (intensity_rgb.shape[1], intensity_rgb.shape[0]), interpolation=cv2.INTER_LINEAR
            )
        intensity_rgb, range_rgb = preprocess_modalities(
            intensity_rgb=intensity_rgb,
            range_rgb=range_rgb,
            preprocess_mode=item.get("preprocess_mode", "resize"),
            target_size=item.get("target_size", 640),
            pad_multiple=item.get("pad_multiple", 16),
            channel_mode=item.get("channel_mode", "rgb"),
        )
        intensity_gray = rgb_to_gray(intensity_rgb)
        height, width = intensity_gray.shape
        modal, meta = make_modal_input(
            intensity_rgb,
            range_rgb,
            modality=item["modality"],
            preprocess_mode=item.get("preprocess_mode", "resize"),
            target_size=item.get("target_size", 640),
            pad_multiple=item.get("pad_multiple", 16),
        )
        box_records = parse_box_records(item, width, height, yolo_bbox_line_to_xyxy)
        if not box_records:
            return None
        gt_instances = build_gt_instances(
            item, width, height, box_records, load_gray, read_polygon_instances, mask_to_boxmask
        )
        grouped_polygon_gt = None
        if gt_instances and item["annotation_type"] == "polygon":
            grouped_polygon_gt = group_gt_polygons_by_boxes(gt_instances, box_records, height, width)
        sam_targets = build_sam_targets_for_image(
            img_path=img_path,
            intensity_rgb=intensity_rgb,
            intensity_gray=intensity_gray,
            box_records=box_records,
            model=self.sam_teacher,
            processor=self.sam_processor,
        )
        instances = []
        for record_index, (record, target_arrays) in enumerate(zip(box_records, sam_targets)):
            cls_id = int(record["class_id"])
            box = record["box"]
            sam, boundary_conf = target_arrays
            gt_mask = np.zeros((height, width), np.float32)
            has_gt = False
            if gt_instances:
                if item["annotation_type"] == "mask":
                    matched = gt_instances[record_index]
                    gt_mask = matched["mask"].astype(np.float32)
                    has_gt = bool(gt_mask.sum() > 0)
                else:
                    matched = grouped_polygon_gt[record_index]
                    if matched is not None:
                        gt_mask = matched["mask"].astype(np.float32)
                        has_gt = bool(gt_mask.sum() > 0)
            padded_h = meta["padded_height"]
            padded_w = meta["padded_width"]

            def pad(array):
                return pad_array_bottom_right(array, padded_h, padded_w, 0.0)[None].astype(np.float32)

            instances.append(
                {
                    "class_id": cls_id,
                    "box": box,
                    "sam": pad(sam),
                    "sam_is_empty": bool(sam.sum() < MIN_PSEUDO_AREA),
                    "boundary_confidence": pad(boundary_conf),
                    "boxmask": pad(mask_to_boxmask(height, width, box)),
                    "gt": pad(gt_mask),
                    "has_gt": has_gt,
                    "weight": class_weight_value(cls_id),
                }
            )
        if not instances:
            return None
        return {
            "img_path": str(img_path),
            "dataset_name": item["dataset_name"],
            "modal": modal,
            "modality_available": (
                item["modality"] != "range",
                USE_RANGE_INPUT and item["range_path"] is not None and item["modality"] != "intensity",
            ),
            "meta": meta,
            "instances": instances,
        }


class UnifiedEvalDataset(Dataset):
    def __init__(self, items):
        self.items = list(items)

    def __len__(self):
        return len(self.items)

    def __getitem__(self, index):
        item = self.items[index]
        img_path = Path(item["image_path"])
        intensity_rgb = load_rgb(img_path)
        if intensity_rgb is None:
            return None
        range_rgb = (
            load_rgb(item["range_path"]) if item["range_path"] is not None else np.zeros_like(intensity_rgb)
        )
        if range_rgb is None:
            return None
        if range_rgb.shape[:2] != intensity_rgb.shape[:2]:
            range_rgb = cv2.resize(
                range_rgb, (intensity_rgb.shape[1], intensity_rgb.shape[0]), interpolation=cv2.INTER_LINEAR
            )
        intensity_rgb, range_rgb = preprocess_modalities(
            intensity_rgb=intensity_rgb,
            range_rgb=range_rgb,
            preprocess_mode=item.get("preprocess_mode", "resize"),
            target_size=item.get("target_size", 640),
            pad_multiple=item.get("pad_multiple", 16),
            channel_mode=item.get("channel_mode", "rgb"),
        )
        intensity_gray = rgb_to_gray(intensity_rgb)
        height, width = intensity_gray.shape
        modal, meta = make_modal_input(
            intensity_rgb,
            range_rgb,
            modality=item["modality"],
            preprocess_mode=item.get("preprocess_mode", "resize"),
            target_size=item.get("target_size", 640),
            pad_multiple=item.get("pad_multiple", 16),
        )
        boxes = parse_box_records(item, width, height, yolo_bbox_line_to_xyxy)
        gt_instances = build_gt_instances(
            {**item, "use_gt": True}, width, height, boxes, load_gray, read_polygon_instances, mask_to_boxmask
        )
        if not boxes or not gt_instances:
            return None
        return {
            "img_path": str(img_path),
            "dataset_name": item["dataset_name"],
            "modal": modal,
            "meta": meta,
            "H": height,
            "W": width,
            "intensity": intensity_gray,
            "boxes": boxes,
            "gt_instances": gt_instances,
        }


def collate_fn(batch):
    return [item for item in batch if item is not None]

# MODEL
# AUGMENTATION
def strong_photometric_augmentation(modal, modality_available):
    """Vary image appearance and occasionally drop one modality to improve robustness without changing geometry."""
    output = modal.clone()
    batch = output.shape[0]
    for index in range(batch):
        contrast = 1.0 + random.uniform(-AUG_CONTRAST, AUG_CONTRAST)
        brightness = random.uniform(-AUG_BRIGHTNESS, AUG_BRIGHTNESS)
        gamma = random.uniform(AUG_GAMMA_MIN, AUG_GAMMA_MAX)
        output[index] = torch.clamp(output[index] * contrast + brightness, 0.0, 1.0)
        output[index] = torch.pow(torch.clamp(output[index], 1e-5, 1.0), gamma)
        if AUG_NOISE_STD > 0:
            output[index] = torch.clamp(
                output[index] + torch.randn_like(output[index]) * AUG_NOISE_STD, 0.0, 1.0
            )
        if random.random() < AUG_BLUR_PROB:
            output[index : index + 1] = F.avg_pool2d(
                F.pad(output[index : index + 1], (1, 1, 1, 1), mode="reflect"), kernel_size=3, stride=1
            )
        intensity_available, range_available = modality_available[index]
        range_available = range_available and USE_RANGE_INPUT
        if not intensity_available:
            output[index, 0 if SINGLE_CHANNEL_MODALITIES else slice(0, 3)].zero_()
        if not range_available:
            output[index, 1 if SINGLE_CHANNEL_MODALITIES else slice(3, 6)].zero_()
        if intensity_available and range_available and random.random() < AUG_MODAL_DROPOUT_PROB:
            if SINGLE_CHANNEL_MODALITIES:
                channel = random.choice([0, 1])
                output[index, channel].zero_()
            else:
                branch = random.choice([slice(0, 3), slice(3, 6)])
                output[index, branch].zero_()
    return output


# LOSSES
def zero_loss_like(tensor_value):
    """Return zero for an inactive loss term while allowing backpropagation."""
    return tensor_value.float().reshape(-1)[0] * 0.0


def weighted_bce(logit, target, weight, valid, eps=1e-6):
    logit = logit.float()
    target = target.float()
    weight = weight.float()
    valid = valid.float()
    loss = F.binary_cross_entropy_with_logits(logit, target, reduction="none")
    weights = weight * valid
    return (loss * weights).sum(dtype=torch.float32) / (weights.sum(dtype=torch.float32) + eps)


def weighted_dice(logit, target, weight, valid, eps=1e-6):
    logit = logit.float()
    target = target.float()
    weight = weight.float()
    valid = valid.float()
    probability = torch.sigmoid(logit)
    weights = weight * valid
    intersection = (weights * probability * target).sum((1, 2, 3), dtype=torch.float32)
    denominator = (weights * probability).sum((1, 2, 3), dtype=torch.float32) + (weights * target).sum(
        (1, 2, 3), dtype=torch.float32
    )
    score = (2.0 * intersection + eps) / (denominator + eps)
    return (1.0 - score.clamp(0.0, 1.0)).mean()


def weighted_tversky(logit, target, weight, valid, alpha_fp, beta_fn, gamma=1.0, eps=1e-6):
    logit = logit.float()
    target = target.float()
    weight = weight.float()
    valid = valid.float()
    probability = torch.sigmoid(logit)
    weights = weight * valid
    tp = (weights * probability * target).sum((1, 2, 3), dtype=torch.float32)
    fp = (weights * probability * (1.0 - target)).sum((1, 2, 3), dtype=torch.float32)
    fn = (weights * (1.0 - probability) * target).sum((1, 2, 3), dtype=torch.float32)
    score = (tp + eps) / (tp + alpha_fp * fp + beta_fn * fn + eps)
    # Fractional gamma (e.g. 1.33) requires a non-negative base.
    score = score.clamp(0.0, 1.0)
    return torch.pow((1.0 - score).clamp_min(0.0), gamma).mean()


def soft_erode(image):
    p1 = -F.max_pool2d(-image, (3, 1), (1, 1), (1, 0))
    p2 = -F.max_pool2d(-image, (1, 3), (1, 1), (0, 1))
    return torch.minimum(p1, p2)


def soft_dilate(image):
    return F.max_pool2d(image, 3, 1, 1)


def soft_open(image):
    return soft_dilate(soft_erode(image))


def soft_skeletonize(image, iterations=10):
    image = image.clamp(0, 1)
    opened = soft_open(image)
    skeleton = F.relu(image - opened)
    for _ in range(iterations):
        image = soft_erode(image)
        opened = soft_open(image)
        delta = F.relu(image - opened)
        skeleton = skeleton + F.relu(delta - skeleton * delta)
    return skeleton


def soft_cldice_loss(logit, target, valid, iterations=10, eps=1e-6):
    logit = logit.float()
    target = target.float()
    valid = valid.float()
    probability = torch.sigmoid(logit) * valid
    target = target * valid
    pred_skeleton = soft_skeletonize(probability, iterations)
    target_skeleton = soft_skeletonize(target, iterations)
    precision_topology = (pred_skeleton * target).sum((1, 2, 3)) / (pred_skeleton.sum((1, 2, 3)) + eps)
    sensitivity_topology = (target_skeleton * probability).sum((1, 2, 3)) / (
        target_skeleton.sum((1, 2, 3)) + eps
    )
    cldice = (2 * precision_topology * sensitivity_topology + eps) / (
        precision_topology + sensitivity_topology + eps
    )
    return (1.0 - cldice).mean()


def soft_boundary(probability):
    dx = torch.abs(probability[..., :, 1:] - probability[..., :, :-1])
    dy = torch.abs(probability[..., 1:, :] - probability[..., :-1, :])
    return torch.clamp(F.pad(dx, (0, 1, 0, 0)) + F.pad(dy, (0, 0, 0, 1)), 0, 1)


def outside_box_loss(logit, boxmask, eps=1e-6):
    logit = logit.float()
    boxmask = boxmask.float()
    probability = torch.sigmoid(logit)
    return ((probability * (1 - boxmask)).sum((1, 2, 3)) / (probability.sum((1, 2, 3)) + eps)).mean()


def projection_loss(logit, boxmask):
    logit = logit.float()
    boxmask = boxmask.float()
    probability = torch.sigmoid(logit) * boxmask
    pred_x = probability.amax(dim=2)
    pred_y = probability.amax(dim=3)
    box_x = boxmask.amax(dim=2)
    box_y = boxmask.amax(dim=3)

    def dice_1d(pred, target, eps=1e-6):
        intersection = (pred * target).sum(dim=-1)
        denominator = pred.sum(dim=-1) + target.sum(dim=-1)
        return (1.0 - (2 * intersection + eps) / (denominator + eps)).mean()

    return 0.5 * (dice_1d(pred_x, box_x) + dice_1d(pred_y, box_y))


def mask_boundary_dice_loss(logit, target, boxmask, eps=1e-6):
    """Measure the mismatch between predicted and GT boundaries inside each box."""
    logit = logit.float()
    target = target.float()
    boxmask = boxmask.float()
    pred_boundary = soft_boundary(torch.sigmoid(logit)) * boxmask
    target_boundary = soft_boundary(target) * boxmask
    intersection = (pred_boundary * target_boundary).sum((1, 2, 3))
    denominator = pred_boundary.sum((1, 2, 3)) + target_boundary.sum((1, 2, 3))
    return (1.0 - (2.0 * intersection + eps) / (denominator + eps)).mean()


def polygon_morphology_guidance_loss(logit, target, boxmask, cls_id):
    """Shape and boundary guidance from real polygon or raster-mask GT."""
    cls_id = semantic_class_id(cls_id)
    ones = torch.ones_like(target)
    bce = weighted_bce(logit, target, ones, boxmask)
    dice = weighted_dice(logit, target, ones, boxmask)
    boundary = mask_boundary_dice_loss(logit, target, boxmask)
    if cls_id in model_config.THIN_CLASSES:
        tversky = weighted_tversky(logit, target, ones, boxmask, alpha_fp=0.45, beta_fn=0.55, gamma=1.33)
        return 0.25 * bce + 0.20 * dice + 0.35 * tversky + 0.20 * boundary
    return 0.35 * bce + 0.35 * dice + 0.30 * boundary


def schedule_weights(epoch):
    """For SAM3: Adjust the SAM3 loss weight over 30 epochs and gradually introduce topology loss."""
    progress = min(1.0, max(0.0, (epoch - 1) / 30.0))
    sam_w = SAM_LOSS_W_START + progress * (SAM_LOSS_W_END - SAM_LOSS_W_START)
    topology_progress = min(1.0, max(0.0, (epoch - TOPOLOGY_START_EPOCH) / 12.0))
    return {"sam": sam_w, "cldice": CLDICE_W_MAX * topology_progress}


def total_instance_loss(
    student_logit, sam, boundary_confidence, boxmask, gt, has_gt, sam_is_empty, cls_id, class_weight, epoch
):
    """Combine SAM3, box, GT shape, and topology losses according to available targets and enabled settings."""
    loss_class_id = semantic_class_id(cls_id)
    weights = schedule_weights(epoch)
    # SAM3 pseudo-mask supervision.
    if sam_is_empty or not USE_SAM3_PSEUDO:
        pseudo_loss = zero_loss_like(student_logit)
        pseudo_confidence = torch.zeros_like(boxmask)
    else:
        pseudo_confidence = boundary_confidence.float() * boxmask.float()
        # Neutral when the multiplier is 1.0.
        if PSEUDO_INSIDE_NEGATIVE_WEIGHT != 1.0:
            pseudo_label_weight = torch.where(
                sam > 0.5, torch.ones_like(sam), torch.full_like(sam, PSEUDO_INSIDE_NEGATIVE_WEIGHT)
            )
            pseudo_confidence = pseudo_confidence * pseudo_label_weight
        bce = weighted_bce(student_logit, sam, pseudo_confidence, boxmask)
        dice = weighted_dice(student_logit, sam, pseudo_confidence, boxmask)
        if loss_class_id in model_config.THIN_CLASSES:
            tversky = weighted_tversky(student_logit, sam, pseudo_confidence, boxmask, 0.65, 0.35, 1.33)
            pseudo_loss = 0.40 * bce + 0.25 * dice + 0.35 * tversky
        else:
            pseudo_loss = 0.50 * bce + 0.50 * dice
    # Bounding-box losses, controlled by ablation settings.
    if USE_BBOX_LOSSES:
        outside = outside_box_loss(student_logit, boxmask)
        projection = projection_loss(student_logit, boxmask)
        projection_w = PROJECTION_W_THIN if loss_class_id in model_config.THIN_CLASSES else PROJECTION_W_BROAD
    else:
        outside = zero_loss_like(student_logit)
        projection = zero_loss_like(student_logit)
        projection_w = 0.0
    # Use the strongest available topology target for thin cracks: real GT
    # first, otherwise a valid SAM3 pseudo mask. This makes --cldice_weight
    # control continuity consistently with GT or SAM3 pseudo supervision.
    effective_has_gt = bool(has_gt) and USE_POLYGON_GUIDANCE
    topology = zero_loss_like(student_logit)
    if weights["cldice"] > 0.0 and loss_class_id in model_config.THIN_CLASSES:
        if effective_has_gt:
            topology = soft_cldice_loss(student_logit, gt, boxmask)
        elif USE_SAM3_PSEUDO and not sam_is_empty:
            topology = soft_cldice_loss(student_logit, sam, boxmask)
    morphology_guidance = (
        polygon_morphology_guidance_loss(student_logit, gt, boxmask, loss_class_id)
        if effective_has_gt
        else zero_loss_like(student_logit)
    )
    sam_scale = POLYGON_SAM_AUX_SCALE if effective_has_gt else 1.0
    total = (
        SAM_LOSS_SCALE * sam_scale * weights["sam"] * pseudo_loss
        + GUIDANCE_LOSS_SCALE * POLYGON_SHAPE_GUIDANCE_W * morphology_guidance
        + OUTSIDE_BOX_W * outside
        + projection_w * projection
        + weights["cldice"] * topology
    ) * class_weight
    return total, {
        "total": float(total.detach()),
        "pseudo": float(pseudo_loss.detach()),
        "morph": float(morphology_guidance.detach()),
        "topology": float(topology.detach()),
        "outside": float(outside.detach()),
        "projection": float(projection.detach()),
        "sam_w": float(weights["sam"]),
        "has_gt": int(effective_has_gt),
        "sam_empty": int(sam_is_empty),
    }


def _checkpoint_state_dict(checkpoint):
    """Extract a model state dict from supported student/model checkpoint formats."""
    if not isinstance(checkpoint, dict):
        raise TypeError("Pretrained checkpoint must be a dictionary.")
    for key in ("student_state_dict", "model_state_dict", "state_dict", "model"):
        value = checkpoint.get(key)
        if isinstance(value, dict):
            return value, key
    if checkpoint and all(isinstance(key, str) for key in checkpoint):
        if any(torch.is_tensor(value) for value in checkpoint.values()):
            return checkpoint, "root"
    raise KeyError("No supported model state dictionary was found.")


def load_pretrained_weights(model, checkpoint_path):
    """Load compatible checkpoint weights, skip incompatible tensors, and adapt input kernels between grayscale and RGB."""
    checkpoint_path = Path(checkpoint_path).expanduser().resolve()
    if not checkpoint_path.exists():
        raise FileNotFoundError(f"Pretrained checkpoint not found: {checkpoint_path}")
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    source, source_name = _checkpoint_state_dict(checkpoint)
    target = model.state_dict()
    transferable = {}
    skipped_shape = []
    unexpected = []
    adapted = []
    loaded_class = []
    for raw_key, value in source.items():
        key = raw_key[7:] if raw_key.startswith("module.") else raw_key
        if key not in target:
            unexpected.append(key)
            continue
        if not torch.is_tensor(value):
            continue
        candidate = value.detach().cpu()
        target_shape = target[key].shape
        if candidate.shape != target_shape:
            is_input_stem = key in {"i1.net.0.weight", "r1.net.0.weight"}
            compatible_conv = (
                is_input_stem
                and candidate.ndim == 4
                and len(target_shape) == 4
                and candidate.shape[0] == target_shape[0]
                and candidate.shape[2:] == target_shape[2:]
            )
            if compatible_conv and candidate.shape[1] == 3 and target_shape[1] == 1:
                candidate = candidate.mean(dim=1, keepdim=True)
                adapted.append(f"{key}:3->1")
            elif compatible_conv and candidate.shape[1] == 1 and target_shape[1] == 3:
                # Preserve activation scale when a grayscale kernel is applied
                # to three input channels.
                candidate = candidate.repeat(1, 3, 1, 1) / 3.0
                adapted.append(f"{key}:1->3")
            else:
                skipped_shape.append((key, tuple(candidate.shape), tuple(target_shape)))
                continue
        transferable[key] = candidate.to(dtype=target[key].dtype)
        if key.startswith(("class_embedding.", "class_affine.")) or ".class_projection." in key:
            loaded_class.append(key)
    result = model.load_state_dict(transferable, strict=False)
    print("\nOptional pretrained initialization")
    print("  checkpoint:", checkpoint_path)
    print("  source state:", source_name)
    print("  loaded tensors:", len(transferable), "/", len(target))
    print("  channel-adapted tensors:", adapted or "none")
    print("  loaded class tensors:", loaded_class or "none")
    print("  skipped shape mismatches:", len(skipped_shape))
    if skipped_shape:
        for item in skipped_shape[:10]:
            print("   ", item)
    print("  source-only tensors:", len(unexpected))
    print("  newly initialized target tensors:", len(result.missing_keys))
    return {
        "checkpoint": str(checkpoint_path),
        "source_state": source_name,
        "loaded_tensors": len(transferable),
        "adapted_tensors": adapted,
        "loaded_class_tensors": loaded_class,
        "skipped_shape_tensors": skipped_shape,
        "missing_target_tensors": list(result.missing_keys),
    }


def load_model_state_strict(model, state_dict, state_name):
    try:
        model.load_state_dict(state_dict, strict=True)
    except RuntimeError as error:
        raise RuntimeError(f"Incompatible {state_name}: {error}") from error


# TRAINING
def tensor(array):
    return torch.from_numpy(array).float().to(device, non_blocking=True)


def flatten_instances(batch):
    records = []
    for sample in batch:
        modal = tensor(sample["modal"])[None]
        for instance in sample["instances"]:
            records.append(
                {
                    "modal": modal,
                    "modality_available": sample["modality_available"],
                    "boxmask": tensor(instance["boxmask"])[None],
                    "sam": tensor(instance["sam"])[None],
                    "boundary_confidence": tensor(instance["boundary_confidence"])[None],
                    "gt": tensor(instance["gt"])[None],
                    "has_gt": bool(instance["has_gt"]),
                    "sam_is_empty": bool(instance["sam_is_empty"]),
                    "class_id": int(instance["class_id"]),
                    "weight": float(instance["weight"]),
                }
            )
    return records


def _cuda_training_enabled():
    return torch.cuda.is_available() and str(device).startswith("cuda")


def _bf16_amp_enabled():
    return _cuda_training_enabled() and TRAIN_PRECISION == "bf16"


def backward_train_batch(student, batch, epoch):
    records = flatten_instances(batch)
    if not records:
        return None, 0, {}
    total_value = 0.0
    part_sums = Counter()
    gt_instances = 0
    for start in range(0, len(records), INSTANCE_MICROBATCH):
        chunk = records[start : start + INSTANCE_MICROBATCH]
        clean_modal = torch.cat([record["modal"] for record in chunk])
        student_modal = strong_photometric_augmentation(
            clean_modal, [record["modality_available"] for record in chunk]
        )
        boxmask = torch.cat([record["boxmask"] for record in chunk])
        model_boxmask = boxmask if USE_BBOX_PROMPT else torch.zeros_like(boxmask)
        sam = torch.cat([record["sam"] for record in chunk]).float()
        boundary_conf = torch.cat([record["boundary_confidence"] for record in chunk]).float()
        gt = torch.cat([record["gt"] for record in chunk]).float()
        class_ids = torch.tensor([record["class_id"] for record in chunk], dtype=torch.long, device=device)
        # BF16 AMP for the network; loss functions perform their numerically
        # sensitive reductions in FP32. FP32 mode disables autocast entirely.
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=_bf16_amp_enabled()):
            student_logit, _ = student(student_modal, model_boxmask, class_ids)
        chunk_loss = zero_loss_like(student_logit)
        for index, record in enumerate(chunk):
            loss, instance_parts = total_instance_loss(
                student_logit[index : index + 1],
                sam[index : index + 1],
                boundary_conf[index : index + 1],
                boxmask[index : index + 1].float(),
                gt[index : index + 1],
                record["has_gt"],
                record["sam_is_empty"],
                record["class_id"],
                record["weight"],
                epoch,
            )
            if not torch.isfinite(loss).all():
                component_text = ", ".join(
                    f"{key}={value}"
                    for key, value in instance_parts.items()
                    if key in {"total", "pseudo", "morph", "topology", "outside", "projection"}
                )
                raise FloatingPointError(
                    f"Non-finite instance loss at epoch={epoch}, "
                    f"microbatch_start={start}, instance_index={index}, "
                    f"class_id={record['class_id']}, has_gt={record['has_gt']}, "
                    f"sam_empty={record['sam_is_empty']}. Components: {component_text}"
                )
            chunk_loss = chunk_loss + loss
            for key in ("pseudo", "morph", "topology", "outside", "projection"):
                part_sums[key] += float(instance_parts.get(key, 0.0))
            gt_instances += int(instance_parts.get("has_gt", 0))
        # Preserve the original batch-level normalization so changing
        # INSTANCE_MICROBATCH does not change the effective gradient scale.
        normalized_loss = chunk_loss / len(records)
        if not torch.isfinite(normalized_loss).all():
            raise FloatingPointError(
                f"Non-finite normalized loss at epoch={epoch}, "
                f"microbatch_start={start}, instances={len(chunk)}."
            )
        normalized_loss.backward()
        total_value += float(chunk_loss.detach())
    count = max(1, len(records))
    parts = {
        "pseudo": part_sums["pseudo"] / count,
        "morph": (part_sums["morph"] / max(1, gt_instances) if gt_instances > 0 else 0.0),
        "topology": part_sums["topology"] / count,
        "outside": part_sums["outside"] / count,
        "projection": part_sums["projection"] / count,
        "gt_used": gt_instances,
    }
    return total_value / count, len(records), parts


# EVALUATION
def safe_div(a, b):
    return float(a / b) if b > 0 else 0.0


def instance_metrics(pred, gt):
    pred, gt = pred.astype(bool), gt.astype(bool)
    tp = int((pred & gt).sum())
    fp = int((pred & ~gt).sum())
    fn = int((~pred & gt).sum())
    return {
        "dice": safe_div(2 * tp, 2 * tp + fp + fn),
        "iou": safe_div(tp, tp + fp + fn),
        "precision": safe_div(tp, tp + fp),
        "recall": safe_div(tp, tp + fn),
    }


def build_macro_report(rows, epoch, source):
    columns = ["epoch", "source", "class_id", "class_name", "instances", "dice", "iou", "precision", "recall"]
    frame = pd.DataFrame(rows)
    if frame.empty:
        return pd.DataFrame(columns=columns)
    output = [
        {
            "epoch": epoch,
            "source": source,
            "class_id": -1,
            "class_name": "all",
            "instances": len(frame),
            "dice": frame.dice.mean(),
            "iou": frame.iou.mean(),
            "precision": frame.precision.mean(),
            "recall": frame.recall.mean(),
        }
    ]
    grouped = frame.groupby(["class_id", "class_name"], as_index=False).agg(
        instances=("image", "count"),
        dice=("dice", "mean"),
        iou=("iou", "mean"),
        precision=("precision", "mean"),
        recall=("recall", "mean"),
    )
    for record in grouped.to_dict("records"):
        record.update({"epoch": epoch, "source": source})
        output.append(record)
    return pd.DataFrame(output)[columns]


def build_dataset_report(rows, epoch, source):
    """Macro instance metrics for each validation dataset."""
    columns = ["epoch", "source", "dataset_name", "instances", "dice", "iou", "precision", "recall"]
    frame = pd.DataFrame(rows)
    if frame.empty:
        return pd.DataFrame(columns=columns)
    grouped = frame.groupby("dataset_name", as_index=False).agg(
        instances=("image", "count"),
        dice=("dice", "mean"),
        iou=("iou", "mean"),
        precision=("precision", "mean"),
        recall=("recall", "mean"),
    )
    grouped.insert(0, "source", source)
    grouped.insert(0, "epoch", epoch)
    return grouped[columns]


def clean_global_prediction_masks(predictions, min_area=GLOBAL_MIN_AREA, min_extent=GLOBAL_MIN_EXTENT):
    """
    Remove only globally tiny connected components from an image-level union.
    A component is removed only when BOTH:
      area < min_area
      max(width, height) < min_extent
    The cleaned global union is then intersected back with every bbox-instance
    prediction, so long thin cracks are preserved even when their area is small.
    """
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


@torch.inference_mode()
def predict_instances_batched(model, modal_np, boxes, class_ids, meta):
    """
    Predict one class-conditioned mask per box in aligned mini-batches.
    ``boxes[i]`` and ``class_ids[i]`` describe the same instance. Each box is
    still evaluated independently; batching only improves CUDA efficiency.
    """
    if not boxes:
        return []
    if len(boxes) != len(class_ids):
        raise ValueError(f"boxes and class_ids must have equal length: {len(boxes)} != {len(class_ids)}")
    ph, pw = meta["padded_height"], meta["padded_width"]
    modal_single = tensor(modal_np)[None]
    predictions = []
    for start in range(0, len(boxes), EVAL_INSTANCE_BATCH):
        end = start + EVAL_INSTANCE_BATCH
        chunk_boxes = boxes[start:end]
        chunk_class_ids = class_ids[start:end]
        batch_size = len(chunk_boxes)
        modal_batch = modal_single.expand(batch_size, -1, -1, -1)
        boxmasks_np = np.stack([mask_to_boxmask(ph, pw, box) for box in chunk_boxes], axis=0)[:, None]
        boxmasks = tensor(boxmasks_np)
        model_boxmasks = boxmasks if USE_BBOX_PROMPT else torch.zeros_like(boxmasks)
        class_id_tensor = torch.tensor(chunk_class_ids, dtype=torch.long, device=device)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=_bf16_amp_enabled()):
            logits, _ = model(modal_batch, model_boxmasks, class_id_tensor)
        probabilities = torch.sigmoid(logits[:, 0]).float().cpu().numpy()
        masks = probabilities >= PRED_THRESHOLD
        if USE_BBOX_EVAL_CLIP:
            masks = masks & boxmasks_np[:, 0].astype(bool)
        for mask in masks:
            predictions.append(crop_padding(mask, meta).astype(bool))
    if GLOBAL_NOISE_CLEANUP:
        predictions = clean_global_prediction_masks(
            predictions, min_area=GLOBAL_MIN_AREA, min_extent=GLOBAL_MIN_EXTENT
        )
    return predictions


COLORS = [
    (230, 25, 75),
    (60, 180, 75),
    (255, 225, 25),
    (0, 130, 200),
    (245, 130, 48),
    (145, 30, 180),
    (70, 240, 240),
    (240, 50, 230),
    (210, 245, 60),
]


def overlay_mask(rgb, mask, box, label, cls_id):
    output = rgb.astype(np.float32).copy()
    color = np.asarray(COLORS[int(cls_id) % len(COLORS)], np.float32)
    output[mask] = 0.55 * output[mask] + 0.45 * color
    output = np.clip(output, 0, 255).astype(np.uint8)
    x1, y1, x2, y2 = box
    cv2.rectangle(output, (x1, y1), (x2, y2), tuple(map(int, color)), 2)
    cv2.putText(
        output, label, (x1, max(18, y1 - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA
    )
    return output


@torch.inference_mode()
def evaluate_model(model, loader, epoch, source="student", overlay_dir=None, append_history=True):
    """Run validation once, computing metrics and saving limited overlays."""
    model.eval()
    rows = []
    visualized = 0
    if overlay_dir is not None:
        overlay_dir = Path(overlay_dir)
        if overlay_dir.exists():
            shutil.rmtree(overlay_dir)
        overlay_dir.mkdir(parents=True, exist_ok=True)
    for batch in tqdm(loader, desc=f"[Validation {source}] epoch {epoch}", leave=False):
        for sample in batch:
            grouped_polygon_gt = group_gt_polygons_by_boxes(
                sample["gt_instances"],
                sample["boxes"],
                sample["meta"]["original_height"],
                sample["meta"]["original_width"],
            )
            image_path = Path(sample["img_path"])
            overlay = np.repeat(sample["intensity"][..., None], 3, axis=-1)
            has_overlay = False
            boxes = [instance["box"] for instance in sample["boxes"]]
            class_ids = [int(instance["class_id"]) for instance in sample["boxes"]]
            predictions = predict_instances_batched(model, sample["modal"], boxes, class_ids, sample["meta"])
            for box_index, (instance, prediction) in enumerate(zip(sample["boxes"], predictions)):
                gt = grouped_polygon_gt[box_index]
                if gt is None:
                    continue
                overlap = gt["box_iou"]
                metrics = instance_metrics(prediction, gt["mask"])
                rows.append(
                    {
                        "image": image_path.name,
                        "dataset_name": sample["dataset_name"],
                        "box_index": box_index,
                        "class_id": instance["class_id"],
                        "class_name": runtime_class_name(instance["class_id"]),
                        "gt_box_iou": overlap,
                        **metrics,
                    }
                )
                if overlay_dir is not None and visualized < NUM_VIS_SAMPLES:
                    overlay = overlay_mask(
                        overlay,
                        prediction,
                        instance["box"],
                        runtime_class_name(instance["class_id"]),
                        instance["class_id"],
                    )
                    has_overlay = True
            if overlay_dir is not None and has_overlay and visualized < NUM_VIS_SAMPLES:
                Image.fromarray(overlay).save(overlay_dir / image_path.name)
                visualized += 1
    summary = build_macro_report(rows, epoch, source)
    dataset_summary = build_dataset_report(rows, epoch, source)
    if append_history and not summary.empty:
        summary.to_csv(
            METRICS_CSV,
            mode="a" if METRICS_CSV.exists() else "w",
            header=not METRICS_CSV.exists(),
            index=False,
        )
    if append_history and not dataset_summary.empty:
        dataset_summary.to_csv(
            DATASET_METRICS_CSV,
            mode="a" if DATASET_METRICS_CSV.exists() else "w",
            header=not DATASET_METRICS_CSV.exists(),
            index=False,
        )
    if summary.empty:
        return 0.0, 0.0, 0.0, summary, dataset_summary
    all_row = summary[summary.class_name == "all"].iloc[0]
    return (float(all_row.dice), float(all_row.iou), float(all_row.recall), summary, dataset_summary)


# CHECKPOINT / SCHEDULER
def collect_preprocessing_profiles(items):
    """Record dataset-specific input preprocessing in the checkpoint.
    """
    profiles = {}
    for item in items:
        name = str(item["dataset_name"])
        mode = str(item.get("preprocess_mode", "resize")).lower()
        profile = {
            "preprocess_mode": mode,
            "target_size": (None if mode == "dynamic_pad" else int(item.get("target_size", 640))),
            "pad_multiple": int(item.get("pad_multiple", 16)),
            "channel_mode": str(item.get("channel_mode", "rgb")).lower(),
        }
        if name in profiles and profiles[name] != profile:
            raise ValueError(f"Inconsistent validation preprocessing for dataset {name}: "
                             f"{profiles[name]} != {profile}")
        profiles[name] = profile
    return profiles


def make_scheduler(optimizer, steps_per_epoch):
    total_steps = max(1, EPOCHS * steps_per_epoch)
    warm_steps = max(1, WARMUP_EPOCHS * steps_per_epoch)

    def multiplier(step):
        if step < warm_steps:
            return (step + 1) / warm_steps
        progress = min(1.0, max(0.0, (step - warm_steps) / max(1, total_steps - warm_steps)))
        return MIN_LR_RATIO + (1 - MIN_LR_RATIO) * 0.5 * (1 + math.cos(math.pi * progress))

    return torch.optim.lr_scheduler.LambdaLR(optimizer, multiplier)


def checkpoint_config(preprocessing_profiles=None):
    profiles = dict(preprocessing_profiles or {})
    return {
        # Per-dataset settings are self-contained, with no external JSON required for inference.
        "preprocessing_profiles": profiles,
        "preprocessing": next(iter(profiles.values())) if len(profiles) == 1 else None,
        "ablation": ABLATION_NAME,
        "polygon_shape_guidance_weight": POLYGON_SHAPE_GUIDANCE_W,
        "prediction_threshold": PRED_THRESHOLD,
        "training_precision": TRAIN_PRECISION,
        "dataset_sampling_requested": DATASET_SAMPLING,
        "dataset_sampling_effective": EFFECTIVE_DATASET_SAMPLING,
        "multimodal_sampling_weight": MULTIMODAL_SAMPLING_WEIGHT,
        "amp_dtype": ("bfloat16" if TRAIN_PRECISION == "bf16" else None),
        "grad_scaler": False,
        "global_noise_cleanup": GLOBAL_NOISE_CLEANUP,
        "global_min_area": GLOBAL_MIN_AREA,
        "global_min_extent": GLOBAL_MIN_EXTENT,
        "cldice_max_weight": CLDICE_W_MAX,
        "topology_start_epoch": (TOPOLOGY_START_EPOCH),
        "sam_loss_start": SAM_LOSS_W_START,
        "sam_loss_end": SAM_LOSS_W_END,
        "sam_loss_multiplier": SAM_LOSS_SCALE,
        "guidance_loss_multiplier": GUIDANCE_LOSS_SCALE,
        "outside_box_weight": OUTSIDE_BOX_W,
        "pseudo_inside_negative_weight": (PSEUDO_INSIDE_NEGATIVE_WEIGHT),
        "binary_internal_class_id": (0 if BINARY_ONLY_EXPERIMENT else None),
        "binary_semantic_class_id": (
            model_config.GENERIC_CRACK_CLASS_ID if BINARY_ONLY_EXPERIMENT else None
        ),
        "has_multiclass_data": HAS_MULTICLASS_DATA,
        "single_channel_modalities": SINGLE_CHANNEL_MODALITIES,
        "channels_per_modality": (1 if SINGLE_CHANNEL_MODALITIES else 3),
        "polygon_sam_aux_scale": POLYGON_SAM_AUX_SCALE,
        "base_channels": BASE_CHANNELS,
        "num_classes": NUM_CLASSES,
        "use_class_conditioning": USE_CLASS_CONDITIONING,
        "use_range_input": USE_RANGE_INPUT,
        "use_gated_fusion": True,
        "use_bbox_prompt": USE_BBOX_PROMPT,
        "use_bbox_losses": USE_BBOX_LOSSES,
        "use_bbox_eval_clip": USE_BBOX_EVAL_CLIP,
        "use_atrous_context": USE_ATROUS_CONTEXT,
        "use_bottleneck": USE_BOTTLENECK,
        "use_local_refinement": USE_LOCAL_REFINEMENT,
        "thin_classes": sorted(model_config.THIN_CLASSES),
        "broad_classes": sorted(model_config.BROAD_CLASSES),
        "generic_crack_class_id": model_config.GENERIC_CRACK_CLASS_ID,
        "class_names": list(model_config.CLASS_NAMES),
    }


def save_training_checkpoint(path, student, optimizer, scheduler, epoch, best_dice, sampler, metadata=None):
    """Save a complete end-of-epoch checkpoint, including optimizer and scheduler."""
    payload = {
        "epoch": int(epoch),
        "student_state_dict": student.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "scheduler_state_dict": scheduler.state_dict(),
        "best_dice": float(best_dice),
        "run_settings": {
            "epochs": EPOCHS,
            "batch_size": BATCH_SIZE,
            "base_lr": BASE_LR,
            "num_classes": NUM_CLASSES,
            "channels_per_modality": 1 if SINGLE_CHANNEL_MODALITIES else 3,
            "ablation": ABLATION_NAME,
            "use_class_conditioning": USE_CLASS_CONDITIONING,
            "use_local_refinement": USE_LOCAL_REFINEMENT,
            "use_atrous_context": USE_ATROUS_CONTEXT,
            "use_bottleneck": USE_BOTTLENECK,
            "dataset_sampling_effective": EFFECTIVE_DATASET_SAMPLING,
        },
        "python_rng_state": random.getstate(),
        "numpy_rng_state": np.random.get_state(),
        "torch_rng_state": torch.get_rng_state(),
        "cuda_rng_states": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
        "sampler_rng_state": (sampler.generator.get_state() if isinstance(sampler, WeightedRandomSampler) else None),
    }
    if metadata:
        payload.update(metadata)
    path = Path(path)
    tmp = path.with_name(path.name + ".tmp")
    try:
        torch.save(payload, tmp)
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def load_resume_checkpoint(path, student, optimizer, scheduler, sampler):
    """Restore model, optimizer, scheduler, sampler, and random-number states."""
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    required = {"student_state_dict", "optimizer_state_dict", "scheduler_state_dict", "epoch",
                "best_dice", "run_settings", "python_rng_state", "numpy_rng_state", "torch_rng_state"}
    missing = required - checkpoint.keys()
    if missing:
        raise ValueError(
            f"{path} is not a complete resume checkpoint (missing {sorted(missing)}). "
            "Full-state checkpoints are required for --resume. "
            "Use --pretrained for model-weight initialization."
        )
    expected = {
        "epochs": EPOCHS,
        "batch_size": BATCH_SIZE,
        "base_lr": BASE_LR,
        "num_classes": NUM_CLASSES,
        "channels_per_modality": 1 if SINGLE_CHANNEL_MODALITIES else 3,
        "ablation": ABLATION_NAME,
        "use_class_conditioning": USE_CLASS_CONDITIONING,
        "use_local_refinement": USE_LOCAL_REFINEMENT,
        "use_atrous_context": USE_ATROUS_CONTEXT,
        "use_bottleneck": USE_BOTTLENECK,
        "dataset_sampling_effective": EFFECTIVE_DATASET_SAMPLING,
    }
    mismatches = {key: (checkpoint["run_settings"].get(key), value) for key, value in expected.items()
                  if checkpoint["run_settings"].get(key) != value}
    if mismatches:
        raise ValueError(f"Resume settings differ from original run: {mismatches}")
    load_model_state_strict(student, checkpoint["student_state_dict"], "student_state_dict")
    optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
    scheduler.load_state_dict(checkpoint["scheduler_state_dict"])
    random.setstate(checkpoint["python_rng_state"])
    np.random.set_state(checkpoint["numpy_rng_state"])
    torch.set_rng_state(checkpoint["torch_rng_state"])
    if torch.cuda.is_available() and checkpoint.get("cuda_rng_states") is not None:
        torch.cuda.set_rng_state_all(checkpoint["cuda_rng_states"])
    if isinstance(sampler, WeightedRandomSampler) and checkpoint.get("sampler_rng_state") is not None:
        sampler.generator.set_state(checkpoint["sampler_rng_state"])
    return int(checkpoint["epoch"]) + 1, float(checkpoint["best_dice"])


def prebuild_pseudo_cache(dataset):
    usable = 0
    for index in tqdm(range(len(dataset)), desc="SAM3 cache"):
        if dataset[index] is not None:
            usable += 1
    print(f"SAM3 cache complete: {usable}/{len(dataset)} usable images")


def build_dataset_sampler(items, mode=DATASET_SAMPLING):
    """
    (Optional) Sample images by dataset size, equally across datasets,
    or with extra weight for range-enabled datasets.
    """
    mode = str(mode).lower()
    if mode not in {"balanced", "modality_aware", "proportional"}:
        raise ValueError(f"Unsupported dataset sampling mode: {mode}")
    dataset_names = [str(item["dataset_name"]) for item in items]
    counts = Counter(dataset_names)
    if not counts:
        return None, counts, {}, {}
    total = float(sum(counts.values()))
    if mode == "proportional" or len(counts) == 1:
        shares = {name: count / total for name, count in counts.items()}
        modality = {name: False for name in counts}
        for item in items:
            name = str(item["dataset_name"])
            item_mode = str(item.get("modality", "both")).lower()
            has_range = item.get("range_path") is not None and item_mode in {"both", "range"}
            modality[name] = modality[name] or has_range
        return None, counts, shares, modality
    # Detect whether each dataset supplies a range branch. A dataset is
    # treated as multimodal when at least one configured item has a range path
    # and its modality mode actually uses that range branch.
    modality = {name: False for name in counts}
    for item in items:
        name = str(item["dataset_name"])
        item_mode = str(item.get("modality", "both")).lower()
        has_range = item.get("range_path") is not None and item_mode in {"both", "range"}
        modality[name] = modality[name] or has_range
    if mode == "balanced":
        dataset_mass = {name: 1.0 for name in counts}
    else:
        dataset_mass = {name: (MULTIMODAL_SAMPLING_WEIGHT if modality[name] else 1.0) for name in counts}
    mass_sum = float(sum(dataset_mass.values()))
    shares = {name: dataset_mass[name] / mass_sum for name in counts}
    # Each image receives its dataset's target probability mass divided by the
    # number of source images in that dataset. WeightedRandomSampler then keeps
    # the epoch length unchanged while matching the requested expected shares.
    sample_weights = torch.tensor([shares[name] / counts[name] for name in dataset_names], dtype=torch.double)
    generator = torch.Generator()
    generator.manual_seed(SEED)
    sampler = WeightedRandomSampler(
        weights=sample_weights, num_samples=len(items), replacement=True, generator=generator
    )
    return sampler, counts, shares, modality


# MAIN
def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--dataset_config",
        required=True,
        type=Path,
        help="Path to the dataset configuration JSON",
    )
    parser.add_argument(
        "--datasets", nargs="+", required=True, help="One or more dataset names defined in the configuration"
    )
    parser.add_argument("--sam3_model", type=Path, default=Path("./models/sam3"))
    parser.add_argument("--output_dir", required=True, type=Path)
    parser.add_argument(
        "--gt_fraction",
        type=float,
        default=0.05,
        help="Fallback GT fraction for annotated training sources; configuration entries override it.",
    )
    parser.add_argument("--epochs", type=int, default=EPOCHS)
    parser.add_argument("--batch_size", type=int, default=BATCH_SIZE)
    parser.add_argument("--num_workers", type=int, default=NUM_WORKERS)
    parser.add_argument("--lr", type=float, default=BASE_LR)
    parser.add_argument(
    "--dataset_sampling",
    choices=("modality_aware", "balanced", "proportional"),
    default=DATASET_SAMPLING,
    help="modality_aware favors datasets with range inputs, balanced gives equal dataset shares, "
    "and proportional follows dataset sizes. Multiclass runs use proportional sampling.",
    )
    parser.add_argument(
    "--multimodal_sampling_weight",
    type=float,
    default=MULTIMODAL_SAMPLING_WEIGHT,
        help="Dataset sampling multiplier for datasets with range inputs in modality_aware mode. " \
        "A value of 2 gives twice the weight of image-only datasets.",
   )
    parser.add_argument(
        "--precision",
        choices=("bf16", "fp32"),
        default=TRAIN_PRECISION,
        help=(
            "Training precision. 'bf16' uses BF16 AMP without GradScaler; "
            "'fp32' disables autocast and trains entirely in FP32."
        ),
    )
    parser.add_argument("--resume", type=Path, default=None,
                        help="Continue training from a full-state best_unified.pt or last_unified.pt checkpoint.")
    parser.add_argument(
        "--pretrained",
        type=Path,
        default=None,
        help=(
            "Optional checkpoint used only for initialization. The source may "
            "come from another compatible run. If omitted, "
            "the model starts from its normal random initialization. "
        ),
    )
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument(
        "--ablation",
        nargs="+",
        default=["no_sam3", "no_clipping"],
        metavar="ABLATION",
        help=(
            "One or more ablations separated by spaces, for example: "
            "--ablation no_guidance no_sam3. Available values: full, "
            "no_sam3, no_guidance, guidance_as_box_only, no_bbox_prompt, "
            "no_bbox_losses, no_bbox, no_clipping, no_range, no_atrous, "
            "no_class_conditioning, no_bottleneck."
        ),
    )
    # Major dataset-wise tuning parameters.
    parser.add_argument("--threshold", type=float, default=PRED_THRESHOLD)
    parser.add_argument(
        "--sam_loss_weight",
        type=float,
        default=1.0,
        help="Multiplier applied to the scheduled SAM3 pseudo loss.",
    )
    parser.add_argument(
        "--guidance_weight",
        type=float,
        default=1.0,
        help="Multiplier applied to the polygon/mask guidance weight.",
    )
    parser.add_argument(
        "--pseudo_inside_negative_weight",
        type=float,
        default=1.0,
        help=(
            "Relative weight for SAM3-negative pixels inside a bbox. "
            "Use values below 1.0 when SAM3 has low recall."
        ),
    )
    parser.add_argument(
        "--outside_box_weight",
        type=float,
        default=OUTSIDE_BOX_W,
        help="Weight of the outside-box probability-mass penalty.",
    )
    # Major loss/schedule parameters that may differ by dataset.
    parser.add_argument(
        "--cldice_weight",
        type=float,
        default=CLDICE_W_MAX,
        help="Maximum clDice/topology weight. Set to 0 for no topology loss.",
    )
    parser.add_argument(
        "--topology_start_epoch",
        type=int,
        default=TOPOLOGY_START_EPOCH,
        help="Epoch after which clDice begins to ramp.",
    )
    parser.add_argument(
        "--sam_loss_end",
        type=float,
        default=SAM_LOSS_W_END,
        help="Final scheduled SAM3 loss weight before applying --sam_loss_weight.",
    )
    parser.add_argument(
        "--use_local_refinement",
        action=argparse.BooleanOptionalAction,
        default=False,
        help=(
            "Enable residual feature refinement with fixed 3x3 and 1x1 convolutions "
            "at all four fusion scales. Disabled by default."
        ),
    )
    return parser.parse_args()


def normalize_ablations(values):
    """Normalize, validate, and deduplicate one or more ablation switches."""
    if isinstance(values, str):
        values = [values]
    aliases = {"no_guidence": "no_guidance"}
    valid = {
        "full",
        "no_sam3",
        "no_guidance",
        "guidance_as_box_only",
        "no_bbox_prompt",
        "no_bbox_losses",
        "no_bbox",
        "no_clipping",
        "no_range",
        "no_atrous",
        "no_class_conditioning",
        "no_bottleneck",
    }
    normalized = []
    for value in values:
        for token in str(value).split(","):
            token = aliases.get(token.strip().lower(), token.strip().lower())
            if not token:
                continue
            if token not in valid:
                raise ValueError(f"Unknown ablation {token!r}. Available values: {', '.join(sorted(valid))}")
            if token not in normalized:
                normalized.append(token)
    if not normalized:
        normalized = ["full"]
    if "full" in normalized and len(normalized) > 1:
        raise ValueError(
            "'full' cannot be combined with ablation switches. "
            "Remove 'full' when disabling multiple components."
        )
    return normalized


def configure_ablation(names):
    global USE_SAM3_PSEUDO, USE_POLYGON_GUIDANCE
    global INCLUDE_GUIDANCE_SOURCE, USE_BBOX_PROMPT
    global USE_BBOX_LOSSES, USE_BBOX_EVAL_CLIP
    global USE_CLASS_CONDITIONING
    global USE_RANGE_INPUT
    global USE_ATROUS_CONTEXT, USE_BOTTLENECK, ABLATION_NAME
    names = normalize_ablations(names)
    active = set(names)
    USE_SAM3_PSEUDO = True
    USE_POLYGON_GUIDANCE = True
    INCLUDE_GUIDANCE_SOURCE = True
    USE_BBOX_PROMPT = True
    USE_BBOX_LOSSES = True
    USE_BBOX_EVAL_CLIP = True
    USE_RANGE_INPUT = True
    USE_ATROUS_CONTEXT = True
    USE_CLASS_CONDITIONING = True
    USE_BOTTLENECK = True
    ABLATION_NAME = "+".join(names)
    if "no_sam3" in active:
        USE_SAM3_PSEUDO = False
    if "no_guidance" in active:
        INCLUDE_GUIDANCE_SOURCE = False
        USE_POLYGON_GUIDANCE = False
    if "guidance_as_box_only" in active:
        USE_POLYGON_GUIDANCE = False
    if "no_bbox_prompt" in active:
        USE_BBOX_PROMPT = False
    if "no_bbox_losses" in active:
        USE_BBOX_LOSSES = False
    if "no_bbox" in active:
        USE_BBOX_PROMPT = False
        USE_BBOX_LOSSES = False
        USE_BBOX_EVAL_CLIP = False
    if "no_clipping" in active:
        USE_BBOX_EVAL_CLIP = False
    if "no_range" in active:
        USE_RANGE_INPUT = False
    if "no_atrous" in active:
        USE_ATROUS_CONTEXT = False
    if "no_class_conditioning" in active:
        USE_CLASS_CONDITIONING = False
    if "no_bottleneck" in active:
        USE_BOTTLENECK = False
    return active


def print_ablation():
    print("\nAblation:", ABLATION_NAME)
    print("  SAM3:", USE_SAM3_PSEUDO)
    print("  guidance source:", INCLUDE_GUIDANCE_SOURCE)
    print("  polygon guidance:", USE_POLYGON_GUIDANCE)
    print("  bbox prompt:", USE_BBOX_PROMPT)
    print("  bbox losses:", USE_BBOX_LOSSES)
    print("  bbox evaluation clipping:", USE_BBOX_EVAL_CLIP)
    print("  learned gated fusion: True (fixed architecture)")
    print("  range:", USE_RANGE_INPUT)
    print("  atrous:", USE_ATROUS_CONTEXT)
    print("  class conditioning:", USE_CLASS_CONDITIONING)
    print("  bottleneck:", USE_BOTTLENECK)
    print("  local refinement:", USE_LOCAL_REFINEMENT)


def is_gt_guidance_item(item):
    """Return True for a training sample selected to use real mask/polygon GT."""
    return bool(item.get("use_gt", False)) and str(item.get("annotation_type", "none")).lower() in {
        "polygon",
        "mask",
    }


def is_fixed_guidance_source(item):
    """Return True only for samples from the fixed pre-split guidance source."""
    return str(item.get("source_name", "")).strip().lower() == "presplit_guidance"


def configure_guidance_items(items):
    output = []
    for item in items:
        copied = dict(item)
        is_fixed_source = is_fixed_guidance_source(copied)
        if is_fixed_source and not INCLUDE_GUIDANCE_SOURCE:
            continue
        if is_gt_guidance_item(copied) and not USE_POLYGON_GUIDANCE:
            copied["use_gt"] = False
        output.append(copied)
    return output


def oversample_guidance_items(items, factor=GUIDANCE_OVERSAMPLE_FACTOR):
    """Repeat fixed-source GT guidance items without changing files or validation."""
    factor = int(factor)
    if factor < 1:
        raise ValueError("GUIDANCE_OVERSAMPLE_FACTOR must be >= 1.")
    output = list(items)
    guidance_items = [item for item in items if is_fixed_guidance_source(item) and is_gt_guidance_item(item)]
    for _ in range(factor - 1):
        output.extend(dict(item) for item in guidance_items)
    return output, len(guidance_items)


def main():
    global PRED_THRESHOLD
    global SAM_LOSS_SCALE
    global GUIDANCE_LOSS_SCALE
    global OUTSIDE_BOX_W
    global PSEUDO_INSIDE_NEGATIVE_WEIGHT
    global CLDICE_W_MAX
    global TOPOLOGY_START_EPOCH
    global SAM_LOSS_W_END
    global device, SAM3_LOCAL_DIR
    global OUT_DIR, PSEUDO_CACHE_DIR, LAST_CKPT_PATH
    global BEST_CKPT_PATH, METRICS_CSV, DATASET_METRICS_CSV
    global BEST_OVERLAY_DIR, TEMP_OVERLAY_DIR
    global RESUME_TRAINING, RESUME_CKPT_PATH
    global EPOCHS, BATCH_SIZE, NUM_WORKERS, BASE_LR, NUM_CLASSES
    global TRAIN_PRECISION, DATASET_SAMPLING, EFFECTIVE_DATASET_SAMPLING, MULTIMODAL_SAMPLING_WEIGHT
    global USE_CLASS_CONDITIONING, USE_BOTTLENECK, BINARY_ONLY_EXPERIMENT
    global HAS_MULTICLASS_DATA, SINGLE_CHANNEL_MODALITIES
    global USE_LOCAL_REFINEMENT
    global CLASS_WEIGHTS
    args = parse_args()
    if args.resume is not None and args.pretrained is not None:
        raise ValueError(
            "Use either --resume for continuing the same run or "
            "--pretrained for a newly initialized run, not both."
        )
    PRED_THRESHOLD = float(args.threshold)
    SAM_LOSS_SCALE = float(args.sam_loss_weight)
    GUIDANCE_LOSS_SCALE = float(args.guidance_weight)
    OUTSIDE_BOX_W = float(args.outside_box_weight)
    PSEUDO_INSIDE_NEGATIVE_WEIGHT = float(args.pseudo_inside_negative_weight)
    if not 0.0 < PRED_THRESHOLD < 1.0:
        raise ValueError("--threshold must be in (0, 1).")
    if SAM_LOSS_SCALE < 0.0:
        raise ValueError("--sam_loss_weight must be >= 0.")
    if GUIDANCE_LOSS_SCALE < 0.0:
        raise ValueError("--guidance_weight must be >= 0.")
    if OUTSIDE_BOX_W < 0.0:
        raise ValueError("--outside_box_weight must be >= 0.")
    if PSEUDO_INSIDE_NEGATIVE_WEIGHT < 0.0:
        raise ValueError("--pseudo_inside_negative_weight must be >= 0.")
    configure_ablation(args.ablation)
    USE_LOCAL_REFINEMENT = bool(args.use_local_refinement)
    CLDICE_W_MAX = float(args.cldice_weight)
    TOPOLOGY_START_EPOCH = int(args.topology_start_epoch)
    SAM_LOSS_W_END = float(args.sam_loss_end)
    if CLDICE_W_MAX < 0.0:
        raise ValueError("--cldice_weight must be >= 0.")
    if TOPOLOGY_START_EPOCH < 0:
        raise ValueError("--topology_start_epoch must be >= 0.")
    if SAM_LOSS_W_END < 0.0:
        raise ValueError("--sam_loss_end must be >= 0.")
    print("\nDataset-wise parameters")
    print("  threshold:", PRED_THRESHOLD)
    print("  SAM loss multiplier:", SAM_LOSS_SCALE)
    print("  guidance multiplier:", GUIDANCE_LOSS_SCALE)
    print("  outside-box weight:", OUTSIDE_BOX_W)
    print("  pseudo inside-negative weight:", PSEUDO_INSIDE_NEGATIVE_WEIGHT)
    print("  clDice max weight:", CLDICE_W_MAX)
    print("  topology start epoch:", TOPOLOGY_START_EPOCH)
    print("  SAM scheduled final weight:", SAM_LOSS_W_END)
    device = args.device
    TRAIN_PRECISION = str(args.precision).lower()
    DATASET_SAMPLING = str(args.dataset_sampling).lower()
    MULTIMODAL_SAMPLING_WEIGHT = float(args.multimodal_sampling_weight)
    if MULTIMODAL_SAMPLING_WEIGHT <= 0.0:
        raise ValueError("--multimodal_sampling_weight must be > 0.")
    if TRAIN_PRECISION == "bf16":
        if not _cuda_training_enabled():
            raise RuntimeError("--precision bf16 requires CUDA. Use --precision fp32 on CPU.")
        if not torch.cuda.is_bf16_supported():
            raise RuntimeError(
                "--precision bf16 was requested, but this GPU/PyTorch build "
                "does not report BF16 support. Use --precision fp32 instead."
            )
    SAM3_LOCAL_DIR = args.sam3_model.expanduser().resolve()
    EPOCHS = int(args.epochs)
    BATCH_SIZE = int(args.batch_size)
    NUM_WORKERS = int(args.num_workers)
    BASE_LR = float(args.lr)
    # Select binary/multiclass behavior from the dataset JSON, not hard-coded names.
    dataset_modes = resolve_selected_dataset_modes(args.dataset_config, args.datasets)
    BINARY_ONLY_EXPERIMENT = all(mode == "binary" for mode in dataset_modes.values())
    contains_binary_data = any(mode == "binary" for mode in dataset_modes.values())
    runtime_classes = None

    if BINARY_ONLY_EXPERIMENT:
        NUM_CLASSES = 1
        USE_CLASS_CONDITIONING = False
        HAS_MULTICLASS_DATA = False
    elif contains_binary_data:
        # Configure joint multiclass and binary training.
        NUM_CLASSES = len(model_config.CLASS_NAMES)
        HAS_MULTICLASS_DATA = True
    else:
        configured_generic_id = int(model_config.GENERIC_CRACK_CLASS_ID)
        if not 0 <= configured_generic_id < len(model_config.CLASS_NAMES):
            raise ValueError("GENERIC_CRACK_CLASS_ID must index CLASS_NAMES")
        configured_multiclass_ids = [
            index for index in range(len(model_config.CLASS_NAMES)) if index != configured_generic_id
        ]
        configured_names = [model_config.CLASS_NAMES[index] for index in configured_multiclass_ids]
        old_to_new = {old_id: new_id for new_id, old_id in enumerate(configured_multiclass_ids)}
        class_definition = {
            "class_names": configured_names,
            "class_prompts": {
                name: model_config.PROMPTS.get(name, name.replace("_", " "))
                for name in configured_names
            },
            "thin_classes": sorted(
                old_to_new[value] for value in model_config.THIN_CLASSES if value in old_to_new
            ),
            "broad_classes": sorted(
                old_to_new[value] for value in model_config.BROAD_CLASSES if value in old_to_new
            ),
        }
        runtime_classes = resolve_multiclass_classes(
            args.dataset_config,
            args.datasets,
            class_definition=class_definition,
        )
        model_config.configure_class_metadata(
            class_names=runtime_classes["class_names"],
            prompts=runtime_classes["class_prompts"],
            thin_classes=runtime_classes["thin_classes"],
            broad_classes=runtime_classes["broad_classes"],
        )
        NUM_CLASSES = int(runtime_classes["num_classes"])
        HAS_MULTICLASS_DATA = True
        USE_CLASS_CONDITIONING = bool(
            USE_CLASS_CONDITIONING and runtime_classes["use_class_conditioning"]
        )

    EFFECTIVE_DATASET_SAMPLING = "proportional" if HAS_MULTICLASS_DATA else DATASET_SAMPLING
    # The released checkpoints use three channels per modality. This remains
    # unchanged; grayscale_repeat in the data config repeats grayscale to RGB.
    SINGLE_CHANNEL_MODALITIES = False
    print_ablation()
    OUT_DIR = Path(args.output_dir)
    PSEUDO_CACHE_DIR = OUT_DIR / "sam3_cache"
    LAST_CKPT_PATH = OUT_DIR / "last_unified.pt"
    BEST_CKPT_PATH = OUT_DIR / "best_unified.pt"
    METRICS_CSV = OUT_DIR / "validation_history.csv"
    DATASET_METRICS_CSV = OUT_DIR / "validation_by_dataset.csv"
    BEST_OVERLAY_DIR = OUT_DIR / "best_overlays"
    TEMP_OVERLAY_DIR = OUT_DIR / "_epoch_overlays"
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    if USE_SAM3_PSEUDO:
        PSEUDO_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    RESUME_TRAINING = args.resume is not None
    RESUME_CKPT_PATH = args.resume
    print("Device:", device)
    print("Training precision:", TRAIN_PRECISION)
    print("Dataset sampling:", EFFECTIVE_DATASET_SAMPLING)
    if EFFECTIVE_DATASET_SAMPLING == "modality_aware":
        print("Multimodal binary dataset sampling weight:", MULTIMODAL_SAMPLING_WEIGHT)
    print("Output:", OUT_DIR.resolve())
    print("Selected datasets:", args.datasets)
    print("Dataset class modes:", dataset_modes)
    print(
        "Active classes:",
        (["Generic_crack"] if BINARY_ONLY_EXPERIMENT else model_config.CLASS_NAMES[:NUM_CLASSES]),
    )
    print("Class conditioning:", USE_CLASS_CONDITIONING)
    print("NUM_CLASSES:", NUM_CLASSES)
    print("Channels per modality:", 1 if SINGLE_CHANNEL_MODALITIES else 3)
    print("DataLoader workers:", NUM_WORKERS)
    if TEMP_OVERLAY_DIR.exists():
        shutil.rmtree(TEMP_OVERLAY_DIR)
    train_items = discover_dataset_items(
        args.dataset_config,
        args.datasets,
        "train",
        args.gt_fraction,
        SPLIT_SEED,
        runtime_classes=runtime_classes,
    )
    val_items = discover_dataset_items(
        args.dataset_config,
        args.datasets,
        "val",
        1.0,
        SPLIT_SEED,
        runtime_classes=runtime_classes,
    )
    train_items = configure_guidance_items(train_items)
    if not train_items:
        raise RuntimeError("No training items remain.")
    # Match the preprocessing used for validation/reported evaluation.
    preprocessing_profiles = collect_preprocessing_profiles(val_items)
    print("Validation preprocessing profiles:", preprocessing_profiles)
    class_counts = count_boxes_per_class(train_items)
    CLASS_WEIGHTS = (
        make_class_weights(class_counts) if USE_CLASS_WEIGHTS else np.ones(NUM_CLASSES, np.float32)
    )
    print("Training images:", len(train_items))
    print("Validation images:", len(val_items))
    print("Train class counts:", class_counts)
    print("Class weights:", CLASS_WEIGHTS)
    sam_processor = sam_teacher = None
    if USE_SAM3_PSEUDO:
        try:
            from transformers import Sam3Model, Sam3Processor
        except (ImportError, AttributeError) as error:
            raise RuntimeError("SAM3 supervision requires Sam3Model and Sam3Processor from transformers.") from error
        if not SAM3_LOCAL_DIR.exists():
            raise RuntimeError(f"SAM3 model directory not found: {SAM3_LOCAL_DIR}")
        sam_processor = Sam3Processor.from_pretrained(SAM3_LOCAL_DIR, local_files_only=True)
        sam_teacher = Sam3Model.from_pretrained(SAM3_LOCAL_DIR, local_files_only=True).to(device).eval()
        for parameter in sam_teacher.parameters():
            parameter.requires_grad_(False)
    if USE_SAM3_PSEUDO:
        print(
            "SAM3 cache mode: boxes are grouped by class per image. "
            "Binary-only datasets use internal class 0 with the "
            "Generic_crack SAM3 prompt; combined multiclass runs map them "
            f"to class {model_config.GENERIC_CRACK_CLASS_ID}."
        )
        cache_dataset = BoxStudentDataset(train_items, sam_teacher, sam_processor)
        prebuild_pseudo_cache(cache_dataset)
        cache_dataset.sam_teacher = None
        cache_dataset.sam_processor = None
        del sam_teacher, sam_processor, cache_dataset
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    else:
        print("SAM3 disabled: no pseudo cache is built.")
    oversampled_train_items, guidance_count = oversample_guidance_items(
        train_items, GUIDANCE_OVERSAMPLE_FACTOR
    )
    print(
        "GT-guidance oversampling:",
        f"{guidance_count} images x{GUIDANCE_OVERSAMPLE_FACTOR};",
        f"effective training images={len(oversampled_train_items)}",
    )
    train_dataset = BoxStudentDataset(oversampled_train_items, None, None)
    val_dataset = UnifiedEvalDataset(val_items)
    train_sampler, sampling_counts, sampling_shares, sampling_modality = build_dataset_sampler(
        oversampled_train_items, EFFECTIVE_DATASET_SAMPLING
    )
    print("Dataset sampling source counts:", dict(sampling_counts))
    print("Datasets with active range modality:", sampling_modality)
    print(
        "Expected dataset sampling shares:",
        {name: round(share, 4) for name, share in sampling_shares.items()},
    )
    loader_kwargs = {
        "num_workers": NUM_WORKERS,
        "collate_fn": collate_fn,
        "pin_memory": (device == "cuda"),
        "worker_init_fn": seed_worker,
        "persistent_workers": (NUM_WORKERS > 0),
    }
    if NUM_WORKERS > 0:
        loader_kwargs["prefetch_factor"] = 2
    train_loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        shuffle=(train_sampler is None),
        sampler=train_sampler,
        drop_last=False,
        **loader_kwargs,
    )
    val_loader = DataLoader(val_dataset, batch_size=1, shuffle=False, drop_last=False, **loader_kwargs)
    student = UncertaintyFusionUNet(
        base=BASE_CHANNELS,
        num_classes=NUM_CLASSES,
        use_class_conditioning=USE_CLASS_CONDITIONING,
        use_atrous_context=USE_ATROUS_CONTEXT,
        use_bottleneck=USE_BOTTLENECK,
        atrous_dilations=ATROUS_DILATIONS,
        channels_per_modality=(1 if SINGLE_CHANNEL_MODALITIES else 3),
        use_local_refinement=(USE_LOCAL_REFINEMENT),
    ).to(device)
    pretrained_report = None
    if args.pretrained is not None:
        pretrained_report = load_pretrained_weights(student, args.pretrained)
    class_parameters = []
    shared_parameters = []
    for name, parameter in student.named_parameters():
        if not parameter.requires_grad:
            continue
        if name.startswith(("class_embedding.", "class_affine.")) or ".class_projection." in name:
            class_parameters.append(parameter)
        else:
            shared_parameters.append(parameter)
    optimizer_groups = [
        {"params": shared_parameters, "lr": BASE_LR, "weight_decay": WEIGHT_DECAY, "group_name": "shared"}
    ]
    if class_parameters:
        optimizer_groups.append(
            {
                "params": class_parameters,
                "lr": BASE_LR * CLASS_PARAMETER_LR_MULTIPLIER,
                "weight_decay": WEIGHT_DECAY,
                "group_name": "class_conditioning",
            }
        )
    optimizer = torch.optim.AdamW(optimizer_groups)
    print("Optimizer learning rates:", {group["group_name"]: group["lr"] for group in optimizer.param_groups})
    steps_per_epoch = len(train_loader)
    scheduler = make_scheduler(optimizer, steps_per_epoch)
    if not RESUME_TRAINING:
        if METRICS_CSV.exists():
            METRICS_CSV.unlink()
        if DATASET_METRICS_CSV.exists():
            DATASET_METRICS_CSV.unlink()
    start_epoch = 1
    best_dice = -1.0
    best_summary = None
    best_dataset_summary = None
    if RESUME_TRAINING:
        start_epoch, best_dice = load_resume_checkpoint(RESUME_CKPT_PATH, student, optimizer, scheduler, train_sampler)
        print(f"Resumed at epoch {start_epoch}; previous best Dice={best_dice:.4f}")
    for epoch in range(start_epoch, EPOCHS + 1):
        student.train()
        loss_sum = 0.0
        used_sum = 0
        progress = tqdm(train_loader, desc=f"Epoch {epoch}/{EPOCHS}")
        for step, batch in enumerate(progress, 1):
            if not batch:
                continue
            optimizer.zero_grad(set_to_none=True)
            loss_value, used, parts = backward_train_batch(student, batch, epoch)
            if loss_value is None:
                continue
            torch.nn.utils.clip_grad_norm_(student.parameters(), GRAD_CLIP_NORM, error_if_nonfinite=True)
            optimizer.step()
            scheduler.step()
            loss_sum += loss_value * used
            used_sum += used
            progress.set_postfix(
                L=f"{loss_value:.4f}",
                used=used,
                gt=parts.get("gt_used", 0),
                sam=f"{parts.get('pseudo', 0):.3f}",
                morph=f"{parts.get('morph', 0):.3f}",
                outside=f"{parts.get('outside', 0):.3f}",
                lr=f"{optimizer.param_groups[0]['lr']:.2e}",
            )
        train_loss = loss_sum / max(1, used_sum)
        dice, iou, recall, summary, dataset_summary = evaluate_model(
            student,
            val_loader,
            epoch,
            source="student",
            overlay_dir=(TEMP_OVERLAY_DIR if SAVE_BEST_OVERLAYS else None),
            append_history=True,
        )
        print(
            f"\n[Epoch {epoch}] train_loss={train_loss:.5f} Dice={dice:.4f} IoU={iou:.4f} Recall={recall:.4f}"
        )
        if not dataset_summary.empty:
            print("\nValidation by dataset")
            print(
                dataset_summary[
                    ["dataset_name", "instances", "dice", "iou", "precision", "recall"]
                ].to_string(index=False)
            )
        if not summary.empty:
            print("\nValidation by class")
            print(
                summary[["class_name", "instances", "dice", "iou", "precision", "recall"]].to_string(
                    index=False
                )
            )
        if dice > best_dice:
            best_dice = dice
            best_summary = summary.copy()
            best_dataset_summary = dataset_summary.copy()
            save_training_checkpoint(
                BEST_CKPT_PATH, student, optimizer, scheduler, epoch, best_dice, train_sampler,
                metadata={
                    "eval_macro_dice": dice,
                    "validation_by_dataset": dataset_summary.to_dict("records"),
                    "class_names": list(model_config.CLASS_NAMES),
                    "config": checkpoint_config(preprocessing_profiles),
                    "dataset_config": Path(args.dataset_config).name,
                    "default_gt_fraction": args.gt_fraction,
                    "pretrained_initialization": pretrained_report,
                    "class_balance": {
                        "effective_beta": EFFECTIVE_BETA,
                        "power": CLASS_WEIGHT_POWER,
                        "minimum": MIN_CLASS_WEIGHT,
                        "maximum": MAX_CLASS_WEIGHT,
                        "class_parameter_lr_multiplier": CLASS_PARAMETER_LR_MULTIPLIER,
                    },
                },
            )
            if SAVE_BEST_OVERLAYS and TEMP_OVERLAY_DIR.exists():
                if BEST_OVERLAY_DIR.exists():
                    shutil.rmtree(BEST_OVERLAY_DIR)
                shutil.move(str(TEMP_OVERLAY_DIR), str(BEST_OVERLAY_DIR))
            print("Saved new best checkpoint:", BEST_CKPT_PATH)
        elif TEMP_OVERLAY_DIR.exists():
            shutil.rmtree(TEMP_OVERLAY_DIR)
        save_training_checkpoint(LAST_CKPT_PATH, student, optimizer, scheduler, epoch, best_dice, train_sampler,
                                 metadata={"class_names": list(model_config.CLASS_NAMES),
                                           "config": checkpoint_config(preprocessing_profiles)})
    print("\nDone.")
    print("Best validation Dice:", best_dice)
    print("Best checkpoint:", BEST_CKPT_PATH)
    if best_dataset_summary is not None and not best_dataset_summary.empty:
        print("\nBest validation by dataset")
        print(
            best_dataset_summary[
                ["dataset_name", "instances", "dice", "iou", "precision", "recall"]
            ].to_string(index=False)
        )
    if best_summary is not None and not best_summary.empty:
        print("\nBest validation by class")
        print(
            best_summary[["class_name", "instances", "dice", "iou", "precision", "recall"]].to_string(
                index=False
            )
        )


if __name__ == "__main__":
    main()
