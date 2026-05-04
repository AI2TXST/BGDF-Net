import cv2
import numpy as np
import torch
import matplotlib.pyplot as plt
import pandas as pd

from PIL import Image
from pathlib import Path
from tqdm import tqdm
from transformers import Sam3Model, Sam3Processor


# CLASSES & PROMPTS
CLASS_NAMES = [
    "Tranverse",
    "Joint",
    "Sealed_Transverse",
    "Longitudinal",
    "Lan_longitudinal",
    "Seadled_longitudinal",
    "Block",
    "Alligator",
    "Pothole",
]

PROMPT_TEMPLATES = {
    "Transverse": "thin crack",
    "Joint": "joint crack",
    "Sealed Transverse": "sealed crack",
    "Longitudinal": "thin crack",
    "Lane longitudinal": "thin crack",
    "Sealed longitudinal": "sealed crack",
    "Block": "block cracks",
    "Alligator": "alligator cracks",
    "Pothole": "pothole crack",

}

# PATHS
IMAGES_DIR = Path("./Test_images")
BOXES_DIR  = Path("./Test_box")

# Ground-truth polygon labels
GT_POLY_DIR = Path("./polygon_some")

# Output directory
VIS_ROOT_DIR = Path("./polysome_40_simple_prompt")
VIS_IMAGES_DIR = VIS_ROOT_DIR / "images"
VIS_OVERLAYS_DIR = VIS_ROOT_DIR / "overlays"
PRED_POLY_DIR = VIS_ROOT_DIR / "pred_polygons"
RESULTS_CSV = VIS_ROOT_DIR / "polygon_eval_results.csv"

VIS_IMAGES_DIR.mkdir(parents=True, exist_ok=True)
VIS_OVERLAYS_DIR.mkdir(parents=True, exist_ok=True)
PRED_POLY_DIR.mkdir(parents=True, exist_ok=True)


# CONFIG
INSTANCE_THRESHOLD = 0.6
MASK_THRESHOLD = 0.6

HARD_CLIP_TO_BOX = False
SOFT_CLIP_SCALE = 1.0

POLY_EPSILON_PX = 0.0

ENFORCE_SINGLE_INSTANCE = True
MIN_COMPONENT_AREA = 120
CENTER_WEIGHT = 2.0

NUM_VIS_SAMPLES = 100

# Set to 1.0 to evaluate all images
SAMPLE_FRAC = 1.0
SEED = 123


device = "cuda" if torch.cuda.is_available() else "cpu"
print("Device:", device)

model = Sam3Model.from_pretrained("facebook/sam3").to(device).eval()
processor = Sam3Processor.from_pretrained("facebook/sam3")


def yolo_bbox_line_to_xyxy(line: str, W: int, H: int):
    p = line.strip().split()
    if len(p) < 5:
        return None

    cls_id = int(float(p[0]))
    cx, cy, bw, bh = map(float, p[1:5])

    cx *= W
    cy *= H
    bw *= W
    bh *= H

    x1 = int(round(cx - bw / 2))
    y1 = int(round(cy - bh / 2))
    x2 = int(round(cx + bw / 2))
    y2 = int(round(cy + bh / 2))

    x1 = max(0, min(W - 1, x1))
    y1 = max(0, min(H - 1, y1))
    x2 = max(0, min(W - 1, x2))
    y2 = max(0, min(H - 1, y2))

    if x2 <= x1 or y2 <= y1:
        return None

    return cls_id, [x1, y1, x2, y2]


def get_text_prompt_for_class(class_id: int) -> str:
    name = CLASS_NAMES[class_id] if 0 <= class_id < len(CLASS_NAMES) else f"class_{class_id}"
    return PROMPT_TEMPLATES.get(name, name)


def expand_box_xyxy(box, W, H, scale=1.10):
    if scale is None or scale <= 1.0:
        return box

    x1, y1, x2, y2 = map(float, box)

    cx = 0.5 * (x1 + x2)
    cy = 0.5 * (y1 + y2)

    w = (x2 - x1 + 1.0) * scale
    h = (y2 - y1 + 1.0) * scale

    nx1 = int(round(cx - w / 2))
    ny1 = int(round(cy - h / 2))
    nx2 = int(round(cx + w / 2))
    ny2 = int(round(cy + h / 2))

    nx1 = max(0, min(W - 1, nx1))
    ny1 = max(0, min(H - 1, ny1))
    nx2 = max(0, min(W - 1, nx2))
    ny2 = max(0, min(H - 1, ny2))

    return [nx1, ny1, nx2, ny2]


def clip_mask_to_box(mask_bool: np.ndarray, box_xyxy):
    x1, y1, x2, y2 = map(int, box_xyxy)

    clipped = np.zeros_like(mask_bool, dtype=bool)
    clipped[y1:y2 + 1, x1:x2 + 1] = mask_bool[y1:y2 + 1, x1:x2 + 1]

    return clipped


def pick_best_mask(results: dict):
    masks = results.get("masks", None)

    if masks is None or len(masks) == 0:
        return None

    if isinstance(masks, torch.Tensor):
        masks_np = masks.detach().cpu().numpy().astype(bool)
    else:
        masks_np = np.asarray(masks).astype(bool)

    scores = results.get("scores", None)

    if scores is not None and len(scores) == masks_np.shape[0]:
        if isinstance(scores, torch.Tensor):
            best = int(torch.argmax(scores).item())
        else:
            best = int(np.argmax(np.asarray(scores)))

        return masks_np[best]

    return masks_np[0]



# MASK CLEANING
def filter_small_components(mask_bool: np.ndarray, min_area: int = 50) -> np.ndarray:
    m = mask_bool.astype(np.uint8)

    num, labels, stats, _ = cv2.connectedComponentsWithStats(m, connectivity=8)

    if num <= 1:
        return mask_bool

    keep = np.zeros_like(mask_bool, dtype=bool)

    for lab in range(1, num):
        area = stats[lab, cv2.CC_STAT_AREA]

        if area >= min_area:
            keep |= labels == lab

    return keep


def pick_best_component_by_area_and_center(mask_bool: np.ndarray, box_xyxy, w_center: float = 2.0):
    m = mask_bool.astype(np.uint8)

    num, labels, stats, centroids = cv2.connectedComponentsWithStats(m, connectivity=8)

    if num <= 1:
        return mask_bool

    x1, y1, x2, y2 = map(float, box_xyxy)

    box_cx = 0.5 * (x1 + x2)
    box_cy = 0.5 * (y1 + y2)

    bw = max(1.0, x2 - x1 + 1.0)
    bh = max(1.0, y2 - y1 + 1.0)

    best_lab = None
    best_score = -1e18

    for lab in range(1, num):
        area = float(stats[lab, cv2.CC_STAT_AREA])
        comp_cx, comp_cy = centroids[lab]

        dx = (comp_cx - box_cx) / bw
        dy = (comp_cy - box_cy) / bh

        dist = (dx * dx + dy * dy) ** 0.5
        score = area / (1.0 + w_center * dist)

        if score > best_score:
            best_score = score
            best_lab = lab

    if best_lab is None:
        return mask_bool

    return labels == best_lab


def enforce_single_instance_spread_blobs(
    mask_bool: np.ndarray,
    box_xyxy,
    min_area: int = 80,
    w_center: float = 2.0,
):
    cleaned = filter_small_components(mask_bool, min_area=min_area)

    if cleaned.sum() == 0:
        cleaned = mask_bool

    return pick_best_component_by_area_and_center(cleaned, box_xyxy, w_center=w_center)


# POLYGON UTILS
def mask_to_polygons_xy(mask_bool: np.ndarray):
    m = mask_bool.astype(np.uint8) * 255

    contours, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    polys = []

    for cnt in contours:
        if len(cnt) < 3:
            continue

        if POLY_EPSILON_PX and POLY_EPSILON_PX > 0:
            cnt = cv2.approxPolyDP(cnt, float(POLY_EPSILON_PX), True)

        if len(cnt) < 3:
            continue

        poly = cnt.reshape(-1, 2).astype(np.float32)
        polys.append(poly)

    return polys


def save_polygons_yolo(poly_path: Path, debug_instances, W: int, H: int):
    """
    Saves predicted polygons in YOLO segmentation format: class_id x1 y1 x2 y2 ... coordinates normalized to [0, 1].
    """
    lines = []

    for inst in debug_instances:
        cid = int(inst["class_id"])

        for poly in inst["polys"]:
            coords = []

            for x, y in poly:
                x_norm = float(x) / float(W)
                y_norm = float(y) / float(H)

                x_norm = np.clip(x_norm, 0.0, 1.0)
                y_norm = np.clip(y_norm, 0.0, 1.0)

                coords.append(x_norm)
                coords.append(y_norm)

            if len(coords) >= 6:
                line = str(cid) + " " + " ".join(f"{v:.6f}" for v in coords)
                lines.append(line)

    poly_path.parent.mkdir(parents=True, exist_ok=True)
    poly_path.write_text("\n".join(lines))


def polygon_txt_to_mask(poly_path: Path, W: int, H: int):
    """
    Reads YOLO segmentation polygon format: class_id x1 y1 x2 y2 x3 y3 ... normalized coordinates.
    """
    mask = np.zeros((H, W), dtype=np.uint8)

    if not poly_path.exists():
        return mask.astype(bool)

    lines = [ln.strip() for ln in poly_path.read_text().splitlines() if ln.strip()]

    for line in lines:
        parts = line.split()

        if len(parts) < 7:
            continue

        coords = list(map(float, parts[1:]))

        if len(coords) % 2 != 0:
            coords = coords[:-1]

        pts = []

        for i in range(0, len(coords), 2):
            x = int(round(coords[i] * W))
            y = int(round(coords[i + 1] * H))

            x = int(np.clip(x, 0, W - 1))
            y = int(np.clip(y, 0, H - 1))

            pts.append([x, y])

        if len(pts) >= 3:
            pts = np.array(pts, dtype=np.int32)
            cv2.fillPoly(mask, [pts], 1)

    return mask.astype(bool)


def dice_iou(pred_mask: np.ndarray, gt_mask: np.ndarray, eps: float = 1e-7):
    pred = pred_mask.astype(bool)
    gt = gt_mask.astype(bool)

    inter = np.logical_and(pred, gt).sum()
    union = np.logical_or(pred, gt).sum()

    pred_sum = pred.sum()
    gt_sum = gt.sum()

    dice = (2.0 * inter + eps) / (pred_sum + gt_sum + eps)
    iou = (inter + eps) / (union + eps)

    return float(dice), float(iou)



# OVERLAY DRAW
def draw_overlay(img_rgb, debug_instances):
    out = img_rgb.copy().astype(np.float32)

    alpha = 0.45
    rng = np.random.default_rng(123)

    for inst in debug_instances:
        color = rng.integers(50, 255, size=3).astype(np.float32)

        cid = int(inst["class_id"])
        box = inst["box"]
        mask = inst["mask"]
        polys = inst["polys"]

        if mask is not None:
            out[mask] = (1 - alpha) * out[mask] + alpha * color

        x1, y1, x2, y2 = map(int, box)

        cv2.rectangle(
            out,
            (x1, y1),
            (x2, y2),
            color=color.tolist(),
            thickness=2,
        )

        name = CLASS_NAMES[cid] if 0 <= cid < len(CLASS_NAMES) else f"class_{cid}"

        font = cv2.FONT_HERSHEY_SIMPLEX
        font_scale = 1.0
        thickness = 2

        cv2.putText(
            out,
            name,
            (x1, max(20, y1 - 8)),
            font,
            font_scale,
            (0, 0, 0),
            thickness,
            cv2.LINE_AA,
        )

        for poly in polys:
            pts = poly.astype(np.int32).reshape(-1, 1, 2)

            cv2.polylines(
                out,
                [pts],
                isClosed=True,
                color=color.tolist(),
                thickness=2,
            )

    return np.clip(out, 0, 255).astype(np.uint8)


# MAIN
exts = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}

all_img_paths = sorted([p for p in IMAGES_DIR.iterdir() if p.suffix.lower() in exts])

eligible = [
    p for p in all_img_paths
    if (BOXES_DIR / f"{p.stem}.txt").exists()
]

if len(eligible) == 0:
    raise RuntimeError("No images found. Check IMAGES_DIR and BOXES_DIR.")

if SAMPLE_FRAC < 1.0:
    n_take = max(1, int(round(len(eligible) * SAMPLE_FRAC)))

    rng = np.random.default_rng(SEED)
    idx = rng.choice(len(eligible), size=n_take, replace=False)

    img_paths = sorted([eligible[i] for i in idx])
else:
    img_paths = eligible

print(f"Total images found: {len(all_img_paths)}")
print(f"Images with boxes: {len(eligible)}")
print(f"Images selected for evaluation: {len(img_paths)}")


results_rows = []
vis_done = 0

for img_path in tqdm(img_paths, desc="Predict + evaluate polygons"):
    label_path = BOXES_DIR / f"{img_path.stem}.txt"
    gt_poly_path = GT_POLY_DIR / f"{img_path.stem}.txt"
    pred_poly_path = PRED_POLY_DIR / f"{img_path.stem}.txt"

    image = Image.open(str(img_path)).convert("RGB")
    W, H = image.size
    img_rgb = np.array(image)

    lines = [ln for ln in label_path.read_text().splitlines() if ln.strip()]

    parsed = [yolo_bbox_line_to_xyxy(ln, W, H) for ln in lines]
    parsed = [p for p in parsed if p is not None]

    debug_instances = []

    for class_id, yolo_box in parsed:
        text_prompt = get_text_prompt_for_class(class_id)

        prompt_box = expand_box_xyxy(
            yolo_box,
            W,
            H,
            scale=SOFT_CLIP_SCALE if not HARD_CLIP_TO_BOX else 1.0,
        )

        inputs = processor(
            images=image,
            text=text_prompt,
            input_boxes=[[prompt_box]],
            input_boxes_labels=[[1]],
            return_tensors="pt",
        ).to(device)

        with torch.no_grad():
            outputs = model(**inputs)

        results = processor.post_process_instance_segmentation(
            outputs,
            target_sizes=inputs["original_sizes"].tolist(),
            threshold=INSTANCE_THRESHOLD,
            mask_threshold=MASK_THRESHOLD,
        )[0]

        mask = pick_best_mask(results)

        if mask is None:
            continue

        if HARD_CLIP_TO_BOX:
            mask = clip_mask_to_box(mask, yolo_box)
        else:
            if SOFT_CLIP_SCALE and SOFT_CLIP_SCALE > 1.0:
                mask = clip_mask_to_box(mask, prompt_box)

        if ENFORCE_SINGLE_INSTANCE:
            mask = enforce_single_instance_spread_blobs(
                mask,
                yolo_box,
                min_area=MIN_COMPONENT_AREA,
                w_center=CENTER_WEIGHT,
            )

        polys = mask_to_polygons_xy(mask)

        if len(polys) == 0:
            continue

        debug_instances.append(
            {
                "class_id": class_id,
                "box": yolo_box,
                "mask": mask,
                "polys": polys,
            }
        )

    # Save predicted polygon
    save_polygons_yolo(pred_poly_path, debug_instances, W, H)

    # Convert GT and prediction polygons to masks
    gt_mask = polygon_txt_to_mask(gt_poly_path, W, H)
    pred_mask = polygon_txt_to_mask(pred_poly_path, W, H)

    dice, iou = dice_iou(pred_mask, gt_mask)

    results_rows.append(
        {
            "image": img_path.name,
            "has_gt_polygon": gt_poly_path.exists(),
            "num_pred_instances": len(debug_instances),
            "dice": dice,
            "iou": iou,
            "gt_area": int(gt_mask.sum()),
            "pred_area": int(pred_mask.sum()),
        }
    )

    # Save overlay
    if len(debug_instances) > 0 and vis_done < NUM_VIS_SAMPLES:
        vis = draw_overlay(img_rgb, debug_instances)

        Image.fromarray(img_rgb).save(
            VIS_IMAGES_DIR / f"{img_path.stem}{img_path.suffix.lower()}"
        )

        Image.fromarray(vis).save(
            VIS_OVERLAYS_DIR / f"{img_path.stem}{img_path.suffix.lower()}"
        )

        vis_done += 1



df = pd.DataFrame(results_rows)
df.to_csv(RESULTS_CSV, index=False)

valid_df = df[df["has_gt_polygon"] == True].copy()

print("Polygon Evaluation Results")
print(f"Total evaluated images: {len(df)}")
print(f"Images with GT polygon: {len(valid_df)}")
print(f"Saved prediction polygons to: {PRED_POLY_DIR}")
print(f"Saved overlays to: {VIS_OVERLAYS_DIR}")
print(f"Saved CSV to: {RESULTS_CSV}")

if len(valid_df) > 0:
    print(f"Mean Dice: {valid_df['dice'].mean():.4f}")
    print(f"Mean IoU : {valid_df['iou'].mean():.4f}")
else:
    print("No ground-truth polygons found.")