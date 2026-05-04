"""
SAM3 box-only weak training.
No EMA.
Ranker.
No polygon training.

After each epoch:
- train using box-only weak supervision
- report TrainLoss / TrainWeakDice / used
- evaluate on polygon images as unseen evaluation
- use SAM3 post_process_instance_segmentation for inference
- report average image-level Dice / IoU
- save epoch overlays
- save regular epoch checkpoint every epoch
- save best checkpoint by average unseen polygon Dice
"""

import os
import cv2
import shutil
import torch
import numpy as np
import pandas as pd

from pathlib import Path
from PIL import Image
from tqdm import tqdm
from collections import Counter

import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from transformers import Sam3Model, Sam3Processor



os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"

SEED = 42
np.random.seed(SEED)
torch.manual_seed(SEED)

device = "cuda" if torch.cuda.is_available() else "cpu"

CLASS_NAMES = [
    "Transverse", "Joint", "Sealed Transverse", "Longitudinal",
    "Lane longitudinal", "Sealed longitudinal", "Block",
    "Alligator", "Pothole",
]

PROMPTS = {
    "Transverse": "transverse cracks",
    "Joint": "joint cracks",
    "Sealed Transverse": "sealed transverse cracks",
    "Longitudinal": "longitudinal cracks",
    "Lane longitudinal": "lane longitudinal cracks",
    "Sealed longitudinal": "sealed longitudinal cracks",
    "Block": "block cracks",
    "Alligator": "alligator cracks",
    "Pothole": "pothole cracks",
}

# Box-only training data
TRAIN_IMAGES_DIR = Path("./Range/images/val")
TRAIN_BOXES_DIR  = Path("./Range/boxes/val")

# Unseen polygon evaluation data
POLY_IMAGES_DIR = Path("./Range/test/Images")
POLY_DIR        = Path("./Range/test/Polygon")

# Output
OUT_DIR = Path("./sam3_box_only_ranker")
OUT_DIR.mkdir(parents=True, exist_ok=True)

BEST_CKPT_PATH = OUT_DIR / "sam3_best_unseen_polygon_dice.pt"
METRICS_CSV = OUT_DIR / "epoch_unseen_polygon_metrics.csv"

# Preprocess
USE_CLAHE = True
CLAHE_CLIP_LIMIT = 8.0
CLAHE_TILE_GRID = (5, 5)

# Training
EPOCHS = 5
BATCH_SIZE = 2
LR = 2e-6
WEIGHT_DECAY = 0.005
MAX_STEPS_PER_EPOCH = 200
MAX_INSTANCES_PER_IMAGE = None

# Trainable SAM3 parts
# mask_decoder only.
UNFREEZE_KEYWORDS = ["mask_decoder"]

# Ranker
RANKER_W_EPOCH1 = 0.10
RANKER_W_EPOCH2P = 0.20
PAIRWISE_K = 32
Q_MARGIN = 0.05
S_MARGIN = 0.20

# Class-wise weak box loss weights
CLASS_LOSS_WEIGHTS = {
    "Transverse":          {"inside": 0.25, "outside": 0.80, "edge": 0.30, "sparse": 0.18},
    "Joint":              {"inside": 0.30, "outside": 0.75, "edge": 0.25, "sparse": 0.12},
    "Sealed Transverse":   {"inside": 0.30, "outside": 0.75, "edge": 0.22, "sparse": 0.10},

    "Longitudinal":        {"inside": 0.25, "outside": 0.80, "edge": 0.30, "sparse": 0.18},
    "Lane longitudinal":   {"inside": 0.25, "outside": 0.80, "edge": 0.30, "sparse": 0.18},
    "Sealed longitudinal": {"inside": 0.30, "outside": 0.75, "edge": 0.22, "sparse": 0.10},

    "Block":              {"inside": 0.45, "outside": 0.65, "edge": 0.22, "sparse": 0.06},
    "Alligator":           {"inside": 0.45, "outside": 0.65, "edge": 0.22, "sparse": 0.06},

    "Pothole":             {"inside": 0.65, "outside": 0.70, "edge": 0.08, "sparse": 0.00},
}

DEFAULT_CLASS_LOSS_WEIGHTS = {
    "inside": 0.45,
    "outside": 0.65,
    "edge": 0.18,
    "sparse": 0.06,
}
# Class weights
USE_CLASS_WEIGHTS = True
EFFECTIVE_BETA = 0.99
MAX_CLASS_WEIGHT = 5.0

# Inference/post-processing, matched to inference SAM3 script
INSTANCE_THRESHOLD = 0.6
MASK_THRESHOLD = 0.6

HARD_CLIP_TO_BOX = False
SOFT_CLIP_SCALE = 1.0

ENFORCE_SINGLE_INSTANCE = True
MIN_COMPONENT_AREA = 50
CENTER_WEIGHT = 2.0

BIN_T_INFER = 0.50
CLIP_TO_BOX = True

SAVE_EVERY_EPOCH = False
SAVE_EPOCH_OVERLAYS = True

BEST_OVERLAY_DIR = OUT_DIR / "best_epoch_overlays"


# IMAGE UTILS
def to_uint8_gray(arr):
    if arr is None:
        return None

    if arr.ndim == 3:
        arr = cv2.cvtColor(arr, cv2.COLOR_BGR2GRAY)

    if arr.dtype == np.uint8:
        return arr

    arr = arr.astype(np.float32)
    mn, mx = float(arr.min()), float(arr.max())

    if mx <= mn + 1e-8:
        return np.zeros_like(arr, dtype=np.uint8)

    arr = (arr - mn) / (mx - mn)
    return (arr * 255.0).clip(0, 255).astype(np.uint8)


def apply_clahe(gray):
    clahe = cv2.createCLAHE(
        clipLimit=CLAHE_CLIP_LIMIT,
        tileGridSize=CLAHE_TILE_GRID,
    )
    return clahe.apply(gray)


def load_range_as_pil_rgb(path):
    raw = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)

    if raw is None:
        return None, None

    gray = to_uint8_gray(raw)

    if USE_CLAHE:
        gray = apply_clahe(gray)

    rgb = np.stack([gray, gray, gray], axis=-1).astype(np.uint8)
    return Image.fromarray(rgb, mode="RGB"), gray


# LABEL UTILS
def class_name(cls_id):
    if 0 <= cls_id < len(CLASS_NAMES):
        return CLASS_NAMES[cls_id]
    return f"class_{cls_id}"


def prompt_for_class(cls_id):
    return PROMPTS.get(class_name(cls_id), class_name(cls_id))


def loss_weights_for_class(cls_id):
    name = class_name(cls_id)
    return CLASS_LOSS_WEIGHTS.get(name, DEFAULT_CLASS_LOSS_WEIGHTS)


def yolo_bbox_line_to_xyxy(line, W, H):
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

    if (x2 - x1) < 2 or (y2 - y1) < 2:
        return None

    return cls_id, [x1, y1, x2, y2]


def yolo_polygon_line_to_mask_box(line, W, H):
    p = line.strip().split()

    if len(p) < 7:
        return None

    cls_id = int(float(p[0]))
    coords = list(map(float, p[1:]))

    if len(coords) % 2 != 0:
        return None

    pts = []

    for i in range(0, len(coords), 2):
        x = int(round(coords[i] * W))
        y = int(round(coords[i + 1] * H))

        x = max(0, min(W - 1, x))
        y = max(0, min(H - 1, y))

        pts.append([x, y])

    pts = np.array(pts, dtype=np.int32)

    if len(pts) < 3:
        return None

    mask = np.zeros((H, W), dtype=np.uint8)
    cv2.fillPoly(mask, [pts], 1)

    ys, xs = np.where(mask > 0)
    if len(xs) == 0:
        return None

    box = [int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())]
    return cls_id, mask, box


def expand_box_xyxy(box, W, H, scale=1.0):
    if scale is None or scale <= 1.0:
        return box

    x1, y1, x2, y2 = map(float, box)

    cx = 0.5 * (x1 + x2)
    cy = 0.5 * (y1 + y2)

    bw = (x2 - x1 + 1.0) * scale
    bh = (y2 - y1 + 1.0) * scale

    nx1 = int(round(cx - bw / 2))
    ny1 = int(round(cy - bh / 2))
    nx2 = int(round(cx + bw / 2))
    ny2 = int(round(cy + bh / 2))

    nx1 = max(0, min(W - 1, nx1))
    ny1 = max(0, min(H - 1, ny1))
    nx2 = max(0, min(W - 1, nx2))
    ny2 = max(0, min(H - 1, ny2))

    return [nx1, ny1, nx2, ny2]


def make_box_mask_288(H, W, box):
    x1, y1, x2, y2 = map(int, box)

    m = np.zeros((H, W), dtype=np.float32)
    m[y1:y2 + 1, x1:x2 + 1] = 1.0

    t = torch.from_numpy(m)[None, None].to(device)
    t = F.interpolate(t, size=(288, 288), mode="nearest")

    return t[0, 0]


# LOSSES / METRICS
def semantic_edge_attention(semantic_seg):
    s = torch.sigmoid(semantic_seg)[0, 0]

    dx = torch.abs(s[:, 1:] - s[:, :-1])
    dy = torch.abs(s[1:, :] - s[:-1, :])

    dx = F.pad(dx, (0, 1, 0, 0))
    dy = F.pad(dy, (0, 0, 0, 1))

    e = dx + dy
    e = e / (e.max() + 1e-6)

    return e.clamp(0, 1)


def inside_box_presence_loss(logit, boxmask, eps=1e-6):
    prob = torch.sigmoid(logit)
    inside_mass = (prob * boxmask).sum()
    box_area = boxmask.sum() + eps
    inside_ratio = inside_mass / box_area
    return 1.0 - inside_ratio.clamp(0, 1)


def outside_box_loss(logit, boxmask, eps=1e-6):
    prob = torch.sigmoid(logit)
    outside = (prob * (1.0 - boxmask)).sum()
    total = prob.sum() + eps
    return outside / total


def edge_alignment_loss(logit, edge_attn, boxmask, eps=1e-6):
    prob = torch.sigmoid(logit)
    inside = prob * boxmask
    edge_score = (inside * edge_attn).sum() / (inside.sum() + eps)
    return 1.0 - edge_score


def area_sparsity_loss(logit, boxmask, eps=1e-7):
    prob = torch.sigmoid(logit)
    inside_area = (prob * boxmask).sum()
    box_area = boxmask.sum() + eps
    return inside_area / box_area


def dice_iou_np(pred_mask, gt_mask, eps=1e-7):
    pred = pred_mask.astype(bool)
    gt = gt_mask.astype(bool)

    inter = np.logical_and(pred, gt).sum()
    union = np.logical_or(pred, gt).sum()

    dice = (2.0 * inter + eps) / (pred.sum() + gt.sum() + eps)
    iou = (inter + eps) / (union + eps)

    return float(dice), float(iou)


@torch.no_grad()
def dice_score(pred_bin, gt_bin, eps=1e-7):
    inter = (pred_bin * gt_bin).sum()
    den = pred_bin.sum() + gt_bin.sum()
    return (2.0 * inter + eps) / (den + eps)


def dice_loss_from_logits(logits, targets, eps=1e-6):
    probs = torch.sigmoid(logits)
    inter = (probs * targets).sum(dim=(1, 2))
    den = probs.sum(dim=(1, 2)) + targets.sum(dim=(1, 2))
    dice = (2.0 * inter + eps) / (den + eps)
    return 1.0 - dice.mean()


# RANKER
class MaskRanker(nn.Module):
    def __init__(self, in_dim=5, hidden=32):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.ReLU(inplace=True),
            nn.Linear(hidden, hidden),
            nn.ReLU(inplace=True),
            nn.Linear(hidden, 1),
        )

    def forward(self, feats):
        return self.net(feats).squeeze(-1)


def boundary_density(mask_prob):
    dx = torch.abs(mask_prob[:, :, 1:] - mask_prob[:, :, :-1]).mean(dim=2)
    dy = torch.abs(mask_prob[:, 1:, :] - mask_prob[:, :-1, :]).mean(dim=2)
    return dx.mean(dim=1) + dy.mean(dim=1)


def candidate_pred_logits(outputs, num_masks):
    if hasattr(outputs, "pred_logits") and outputs.pred_logits is not None:
        plog = outputs.pred_logits[0]
        if plog.numel() == num_masks:
            return plog

    return torch.zeros(num_masks, device=device, dtype=torch.float32)


def ranker_features(mask_logits, pred_logits, boxmask, edge_attn):
    prob = torch.sigmoid(mask_logits)
    eps = 1e-6

    conf = torch.sigmoid(pred_logits).reshape(-1).clamp(0, 1)

    box_area = boxmask.sum() + eps
    inside_mass = (prob * boxmask[None]).sum(dim=(1, 2))
    total_mass = prob.sum(dim=(1, 2)) + eps
    outside_mass = (prob * (1.0 - boxmask)[None]).sum(dim=(1, 2))
    edge_mass = (prob * edge_attn[None]).sum(dim=(1, 2))

    inside_fill = (inside_mass / box_area).clamp(0, 5.0)
    outside_ratio = (outside_mass / total_mass).clamp(0, 1.0)
    edge_agree = (edge_mass / total_mass).clamp(0, 1.0)
    bnd = boundary_density(prob).clamp(0, 2.0)

    return torch.stack(
        [conf, inside_fill, outside_ratio, edge_agree, bnd],
        dim=1,
    )


def pairwise_rank_loss(scores, q, k_pairs=32, q_margin=0.05, s_margin=0.20):
    K = scores.numel()

    if K < 2:
        return scores.sum() * 0.0

    i = torch.randint(0, K, (k_pairs,), device=scores.device)
    j = torch.randint(0, K, (k_pairs,), device=scores.device)

    qi = q[i]
    qj = q[j]

    valid = qi > qj + q_margin

    if valid.sum() == 0:
        return scores.sum() * 0.0

    si = scores[i]
    sj = scores[j]
    loss = F.relu(s_margin - (si - sj))

    return loss[valid].mean()


# DATASETS
class BoxTrainDataset(Dataset):
    def __init__(self, images_dir, boxes_dir):
        self.items = []
        exts = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}

        for img_path in sorted(images_dir.iterdir()):
            if img_path.suffix.lower() not in exts:
                continue

            box_path = boxes_dir / f"{img_path.stem}.txt"

            if box_path.exists():
                self.items.append((img_path, box_path))

    def __len__(self):
        return len(self.items)

    def __getitem__(self, idx):
        img_path, box_path = self.items[idx]

        pil_img, gray = load_range_as_pil_rgb(img_path)

        if pil_img is None:
            return None

        H, W = gray.shape[:2]
        instances = []

        for line in box_path.read_text().splitlines():
            if not line.strip():
                continue

            parsed = yolo_bbox_line_to_xyxy(line, W, H)

            if parsed is None:
                continue

            cls_id, gt_box = parsed

            if cls_id < 0 or cls_id >= len(CLASS_NAMES):
                continue

            prompt_box = expand_box_xyxy(gt_box, W, H, SOFT_CLIP_SCALE)

            instances.append({
                "class_id": cls_id,
                "gt_box": gt_box,
                "prompt_box": prompt_box,
                "prompt": prompt_for_class(cls_id),
                "w": class_weight_tensor(cls_id),
            })

        if not instances:
            return None

        if MAX_INSTANCES_PER_IMAGE is not None and len(instances) > MAX_INSTANCES_PER_IMAGE:
            idxs = np.random.choice(
                len(instances),
                size=int(MAX_INSTANCES_PER_IMAGE),
                replace=False,
            )
            instances = [instances[i] for i in idxs]

        return {
            "img_path": str(img_path),
            "pil_img": pil_img,
            "gray": gray,
            "H": H,
            "W": W,
            "instances": instances,
        }


class PolygonEvalDataset(Dataset):
    def __init__(self, images_dir, polygon_dir):
        self.items = []
        exts = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}

        for img_path in sorted(images_dir.iterdir()):
            if img_path.suffix.lower() not in exts:
                continue

            poly_path = polygon_dir / f"{img_path.stem}.txt"

            if poly_path.exists():
                self.items.append((img_path, poly_path))

    def __len__(self):
        return len(self.items)

    def __getitem__(self, idx):
        img_path, poly_path = self.items[idx]

        pil_img, gray = load_range_as_pil_rgb(img_path)

        if pil_img is None:
            return None

        H, W = gray.shape[:2]
        instances = []

        for line in poly_path.read_text().splitlines():
            if not line.strip():
                continue

            parsed = yolo_polygon_line_to_mask_box(line, W, H)

            if parsed is None:
                continue

            cls_id, mask_np, gt_box = parsed

            if cls_id < 0 or cls_id >= len(CLASS_NAMES):
                continue

            prompt_box = expand_box_xyxy(gt_box, W, H, SOFT_CLIP_SCALE)

            instances.append({
                "class_id": cls_id,
                "mask_np": mask_np.astype(bool),
                "gt_box": gt_box,
                "prompt_box": prompt_box,
                "prompt": prompt_for_class(cls_id),
            })

        if not instances:
            return None

        return {
            "img_path": str(img_path),
            "pil_img": pil_img,
            "gray": gray,
            "H": H,
            "W": W,
            "instances": instances,
        }


def collate_fn(batch):
    return [b for b in batch if b is not None]


# CLASS WEIGHTS
def count_boxes_per_class(images_dir, boxes_dir):
    counts = Counter()
    exts = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}

    for img_path in sorted(images_dir.iterdir()):
        if img_path.suffix.lower() not in exts:
            continue

        box_path = boxes_dir / f"{img_path.stem}.txt"

        if not box_path.exists():
            continue

        for line in box_path.read_text().splitlines():
            if not line.strip():
                continue

            cls_id = int(float(line.split()[0]))

            if 0 <= cls_id < len(CLASS_NAMES):
                counts[cls_id] += 1

    return [counts.get(i, 0) for i in range(len(CLASS_NAMES))]


def make_class_weights(counts):
    weights = []

    for n in counts:
        n = max(1, int(n))
        w = (1.0 - EFFECTIVE_BETA) / (1.0 - EFFECTIVE_BETA ** n + 1e-6)
        weights.append(w)

    weights = np.array(weights, dtype=np.float32)
    weights = weights / (weights.mean() + 1e-6)
    weights = np.clip(weights, 0.0, MAX_CLASS_WEIGHT)
    weights = weights / (weights.mean() + 1e-6)

    return torch.tensor(weights, dtype=torch.float32, device=device)


CLASS_WEIGHTS = None

if USE_CLASS_WEIGHTS:
    class_counts = count_boxes_per_class(TRAIN_IMAGES_DIR, TRAIN_BOXES_DIR)
    CLASS_WEIGHTS = make_class_weights(class_counts)
    print("Class counts:", class_counts)
    print("Class weights:", CLASS_WEIGHTS.detach().cpu().numpy())


def class_weight_tensor(cls_id):
    if CLASS_WEIGHTS is None:
        return None
    return CLASS_WEIGHTS[cls_id]


# MODEL
print("Device:", device)

processor = Sam3Processor.from_pretrained("facebook/sam3")
model = Sam3Model.from_pretrained("facebook/sam3").to(device)

for p in model.parameters():
    p.requires_grad = False

trainable_count = 0
for name, p in model.named_parameters():
    if any(k in name for k in UNFREEZE_KEYWORDS):
        p.requires_grad = True
        trainable_count += p.numel()

print("Trainable params:", trainable_count)
print("Trainable keys:", UNFREEZE_KEYWORDS)

ranker = MaskRanker(in_dim=5, hidden=32).to(device).train()

optimizer = torch.optim.AdamW(
    [p for p in model.parameters() if p.requires_grad] + list(ranker.parameters()),
    lr=LR,
    weight_decay=WEIGHT_DECAY,
)

scaler = torch.cuda.amp.GradScaler(enabled=(device == "cuda"))


# DATALOADERS
train_ds = BoxTrainDataset(TRAIN_IMAGES_DIR, TRAIN_BOXES_DIR)
eval_ds = PolygonEvalDataset(POLY_IMAGES_DIR, POLY_DIR)

train_dl = DataLoader(
    train_ds,
    batch_size=BATCH_SIZE,
    shuffle=True,
    num_workers=0,
    collate_fn=collate_fn,
)

eval_dl = DataLoader(
    eval_ds,
    batch_size=1,
    shuffle=False,
    num_workers=0,
    collate_fn=collate_fn,
)

print("Train box images:", len(train_ds))
print("Unseen polygon eval images:", len(eval_ds))


# TRAINING
def select_best_weak_candidate(masks, semantic_seg, boxmask, class_id, outputs=None, use_ranker=False):
    edge_attn = semantic_edge_attention(semantic_seg)
    lw = loss_weights_for_class(class_id)
    losses = []

    for k in range(masks.shape[0]):
        logit = masks[k]

        loss = (
            lw["inside"] * inside_box_presence_loss(logit, boxmask)
            + lw["outside"] * outside_box_loss(logit, boxmask)
            + lw["edge"] * edge_alignment_loss(logit, edge_attn, boxmask)
            + lw["sparse"] * area_sparsity_loss(logit, boxmask) 
        )

        losses.append(loss)

    losses = torch.stack(losses)

    pred_logits = candidate_pred_logits(outputs, masks.shape[0]) if outputs is not None else torch.zeros(
        masks.shape[0],
        device=masks.device,
        dtype=torch.float32,
    )

    feats = ranker_features(
        mask_logits=masks,
        pred_logits=pred_logits,
        boxmask=boxmask,
        edge_attn=edge_attn,
    )

    scores = ranker(feats)

    # Lower weak loss means better candidate, so quality target is negative weak loss.
    q = (-losses).detach()

    rank_loss = pairwise_rank_loss(
        scores=scores,
        q=q,
        k_pairs=PAIRWISE_K,
        q_margin=Q_MARGIN,
        s_margin=S_MARGIN,
    )

    if use_ranker:
        best_k = int(torch.argmax(scores).item())
    else:
        best_k = int(torch.argmin(losses).item())

    return masks[best_k], losses[best_k], best_k, rank_loss


def compute_train_loss(batch, epoch):
    total_loss = None
    total_weak_dice = 0.0
    total_rank_loss = 0.0
    used = 0

    use_ranker_select = epoch >= 2
    ranker_w = RANKER_W_EPOCH2P if epoch >= 2 else RANKER_W_EPOCH1

    for sample in batch:
        pil_img = sample["pil_img"]
        H, W = sample["H"], sample["W"]

        for inst in sample["instances"]:
            prompt = inst["prompt"]
            prompt_box = inst["prompt_box"]
            gt_box = inst["gt_box"]
            w = inst["w"]

            boxmask = make_box_mask_288(H, W, gt_box)

            inputs = processor(
                images=pil_img,
                text=prompt,
                input_boxes=[[prompt_box]],
                input_boxes_labels=[[1]],
                return_tensors="pt",
            ).to(device)

            with torch.amp.autocast("cuda", enabled=(device == "cuda")):
                out = model(**inputs)

                pred_logit, weak_loss, _, rank_loss = select_best_weak_candidate(
                    masks=out.pred_masks[0],
                    semantic_seg=out.semantic_seg,
                    boxmask=boxmask,
                    class_id=inst["class_id"],
                    outputs=out,
                    use_ranker=use_ranker_select,
                )

                loss = weak_loss + ranker_w * rank_loss

                if w is not None:
                    loss = loss * w
                    rank_loss = rank_loss * w

            with torch.no_grad():
                pred_bin = (torch.sigmoid(pred_logit) > BIN_T_INFER).float()
                weak_dice = dice_score(pred_bin * boxmask, boxmask)
                total_weak_dice += float(weak_dice.item())
                total_rank_loss += float(rank_loss.detach().item())

            total_loss = loss if total_loss is None else total_loss + loss
            used += 1

    if used == 0:
        return None, 0, 0.0, 0.0

    # step-wise batch average
    return total_loss / used, used, total_weak_dice / used, total_rank_loss / used

# Inference SAM3-style post-processing, evaluation, and overlay drawing
def clip_mask_to_box(mask_bool, box):
    x1, y1, x2, y2 = map(int, box)

    clipped = np.zeros_like(mask_bool, dtype=bool)
    clipped[y1:y2 + 1, x1:x2 + 1] = mask_bool[y1:y2 + 1, x1:x2 + 1]

    return clipped


def pick_best_mask(results):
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


def filter_small_components(mask_bool, min_area):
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


def pick_best_component_by_area_and_center(mask_bool, box, w_center):
    m = mask_bool.astype(np.uint8)
    num, labels, stats, centroids = cv2.connectedComponentsWithStats(m, connectivity=8)

    if num <= 1:
        return mask_bool

    x1, y1, x2, y2 = map(float, box)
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


def enforce_single_instance(mask_bool, box):
    cleaned = filter_small_components(mask_bool, MIN_COMPONENT_AREA)

    if cleaned.sum() == 0:
        cleaned = mask_bool

    return pick_best_component_by_area_and_center(
        cleaned,
        box,
        CENTER_WEIGHT,
    )


def overlay_mask(rgb, mask, box, label):
    out = rgb.copy().astype(np.float32)

    color = np.array([255, 0, 0], dtype=np.float32)
    out[mask] = 0.55 * out[mask] + 0.45 * color

    x1, y1, x2, y2 = map(int, box)

    cv2.rectangle(out, (x1, y1), (x2, y2), (0, 255, 0), 2)

    cv2.putText(
        out,
        label,
        (x1, max(20, y1 - 5)),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.6,
        (0, 0, 0),
        3,
        cv2.LINE_AA,
    )

    cv2.putText(
        out,
        label,
        (x1, max(20, y1 - 5)),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.6,
        (255, 255, 255),
        1,
        cv2.LINE_AA,
    )

    return np.clip(out, 0, 255).astype(np.uint8)


@torch.no_grad()
def evaluate_unseen_polygons(epoch, save_overlays=True, overlay_dir=None):
    model.eval()

    rows = []
    image_dices = []
    image_ious = []

    if overlay_dir is not None:
        overlay_dir.mkdir(parents=True, exist_ok=True)

    for batch in tqdm(eval_dl, desc=f"[Unseen Polygon Eval] epoch {epoch}", leave=False):
        if not batch:
            continue

        for sample in batch:
            img_path = Path(sample["img_path"])
            pil_img = sample["pil_img"]
            gray = sample["gray"]
            H, W = sample["H"], sample["W"]

            rgb = np.stack([gray, gray, gray], axis=-1).astype(np.uint8)
            overlay = rgb.copy()

            # Image-level union masks
            image_pred_mask = np.zeros((H, W), dtype=bool)
            image_gt_mask = np.zeros((H, W), dtype=bool)

            pred_instance_count = 0

            for inst in sample["instances"]:
                cls_id = inst["class_id"]
                prompt = inst["prompt"]
                yolo_box = inst["gt_box"]
                gt_mask = inst["mask_np"].astype(bool)

                image_gt_mask |= gt_mask

                prompt_box = expand_box_xyxy(
                    yolo_box,
                    W,
                    H,
                    scale=SOFT_CLIP_SCALE if not HARD_CLIP_TO_BOX else 1.0,
                )

                inputs = processor(
                    images=pil_img,
                    text=prompt,
                    input_boxes=[[prompt_box]],
                    input_boxes_labels=[[1]],
                    return_tensors="pt",
                ).to(device)

                outputs = model(**inputs)

                results = processor.post_process_instance_segmentation(
                    outputs,
                    target_sizes=inputs["original_sizes"].tolist(),
                    threshold=INSTANCE_THRESHOLD,
                    mask_threshold=MASK_THRESHOLD,
                )[0]

                pred_mask = pick_best_mask(results)

                if pred_mask is None:
                    continue

                pred_mask = pred_mask.astype(bool)

                if HARD_CLIP_TO_BOX:
                    pred_mask = clip_mask_to_box(pred_mask, yolo_box)
                else:
                    if SOFT_CLIP_SCALE and SOFT_CLIP_SCALE > 1.0:
                        pred_mask = clip_mask_to_box(pred_mask, prompt_box)

                if CLIP_TO_BOX:
                    pred_mask = clip_mask_to_box(pred_mask, yolo_box)

                if ENFORCE_SINGLE_INSTANCE:
                    pred_mask = enforce_single_instance(pred_mask, yolo_box)

                image_pred_mask |= pred_mask
                pred_instance_count += 1

                if save_overlays and overlay_dir is not None:
                    overlay = overlay_mask(
                        overlay,
                        pred_mask,
                        yolo_box,
                        class_name(cls_id),
                    )

            dice, iou = dice_iou_np(image_pred_mask, image_gt_mask)

            image_dices.append(dice)
            image_ious.append(iou)

            rows.append({
                "epoch": epoch,
                "image": img_path.name,
                "dice": dice,
                "iou": iou,
                "gt_area": int(image_gt_mask.sum()),
                "pred_area": int(image_pred_mask.sum()),
                "num_pred_instances": pred_instance_count,
                "num_gt_instances": len(sample["instances"]),
            })

            if save_overlays and overlay_dir is not None:
                Image.fromarray(overlay).save(overlay_dir / img_path.name)

    model.train()

    epoch_df = pd.DataFrame(rows)
    epoch_csv = OUT_DIR / f"unseen_polygon_epoch_{epoch:03d}.csv"
    epoch_df.to_csv(epoch_csv, index=False)

    if not image_dices:
        return 0.0, 0.0

    # true epoch-wise average over images
    return float(np.mean(image_dices)), float(np.mean(image_ious))


# MAIN LOOP
best_unseen_dice = -1.0

METRICS_CSV.write_text(
    "epoch,train_loss,train_weak_dice,unseen_dice,unseen_iou,used\n"
)

for epoch in range(1, EPOCHS + 1):
    model.train()
    ranker.train()

    epoch_total_loss_weighted = 0.0
    epoch_total_weak_dice = 0.0
    epoch_total_instances = 0
    epoch_total_rank_loss = 0.0

    pbar = tqdm(train_dl, desc=f"Epoch {epoch}/{EPOCHS}")

    for step, batch in enumerate(pbar, start=1):
        if not batch:
            continue

        optimizer.zero_grad(set_to_none=True)

        loss, used, weak_dice, rank_loss = compute_train_loss(batch, epoch)

        if loss is None:
            continue

        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()

        epoch_total_rank_loss += float(rank_loss) * used

        # Step-wise display: current batch
        pbar.set_postfix({
            "L": f"{loss.item():.4f}",
            "weakD": f"{weak_dice:.3f}",
            "used": used,
            "rL": f"{rank_loss:.4f}",
            "sel": "ranker" if epoch >= 2 else "weak",
        })

        # Epoch-wise true average weighted by used instances
        epoch_total_loss_weighted += float(loss.item()) * used
        epoch_total_weak_dice += float(weak_dice) * used
        epoch_total_instances += used

        if MAX_STEPS_PER_EPOCH is not None and step >= MAX_STEPS_PER_EPOCH:
            break

    train_loss = epoch_total_loss_weighted / max(1, epoch_total_instances)
    train_weak_dice = epoch_total_weak_dice / max(1, epoch_total_instances)
    train_rank_loss = epoch_total_rank_loss / max(1, epoch_total_instances)

    print(
        f"[Train Epoch {epoch}] "
        f"TrainLoss={train_loss:.4f} "
        f"TrainWeakDice={train_weak_dice:.4f} "
        f"RankLoss={train_rank_loss:.4f} "
        f"used={epoch_total_instances}"
    )

    epoch_overlay_dir = OUT_DIR / "epoch_overlays" / f"epoch_{epoch:03d}"

    unseen_dice, unseen_iou = evaluate_unseen_polygons(
        epoch=epoch,
        save_overlays=SAVE_EPOCH_OVERLAYS,
        overlay_dir=epoch_overlay_dir,
    )

    print(
        f"[Unseen Eval Epoch {epoch}] "
        f"Dice={unseen_dice:.4f} "
        f"IoU={unseen_iou:.4f}"
    )

    with METRICS_CSV.open("a") as f:
        f.write(
            f"{epoch},{train_loss:.6f},{train_weak_dice:.6f},"
            f"{unseen_dice:.6f},{unseen_iou:.6f},{epoch_total_instances}\n"
        )

    ckpt = {
        "epoch": epoch,
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "train_loss": train_loss,
        "train_weak_dice": train_weak_dice,
        "unseen_polygon_dice": unseen_dice,
        "unseen_polygon_iou": unseen_iou,
        "train_rank_loss": train_rank_loss,
        "ranker_state_dict": ranker.state_dict(),
        "class_names": CLASS_NAMES,
        "prompts": PROMPTS,
        "config": {
            "LR": LR,
            "BATCH_SIZE": BATCH_SIZE,
            "EPOCHS": EPOCHS,
            "RANKER_W_EPOCH1": RANKER_W_EPOCH1,
            "RANKER_W_EPOCH2P": RANKER_W_EPOCH2P,
            "PAIRWISE_K": PAIRWISE_K,
            "Q_MARGIN": Q_MARGIN,
            "S_MARGIN": S_MARGIN,
            "UNFREEZE_KEYWORDS": UNFREEZE_KEYWORDS,
            "CLASS_LOSS_WEIGHTS": CLASS_LOSS_WEIGHTS,
            "DEFAULT_CLASS_LOSS_WEIGHTS": DEFAULT_CLASS_LOSS_WEIGHTS,
            "INSTANCE_THRESHOLD": INSTANCE_THRESHOLD,
            "MASK_THRESHOLD": MASK_THRESHOLD,
            "SOFT_CLIP_SCALE": SOFT_CLIP_SCALE,
            "HARD_CLIP_TO_BOX": HARD_CLIP_TO_BOX,
            "CLIP_TO_BOX": CLIP_TO_BOX,
            "ENFORCE_SINGLE_INSTANCE": ENFORCE_SINGLE_INSTANCE,
            "MIN_COMPONENT_AREA": MIN_COMPONENT_AREA,
            "CENTER_WEIGHT": CENTER_WEIGHT,
        },
    }

    # Best checkpoint is selected by average unseen polygon Dice.
    if unseen_dice > best_unseen_dice:
        best_unseen_dice = unseen_dice
        torch.save(ckpt, BEST_CKPT_PATH)

        print(
            f"Saved best training checkpoint by unseen Dice: {BEST_CKPT_PATH} "
            f"(Dice={unseen_dice:.4f}, IoU={unseen_iou:.4f})"
        )

        if SAVE_EPOCH_OVERLAYS:
            BEST_OVERLAY_DIR.mkdir(parents=True, exist_ok=True)
            best_epoch_overlay_dir = BEST_OVERLAY_DIR / f"epoch_{epoch:03d}_dice_{unseen_dice:.4f}"

            if best_epoch_overlay_dir.exists():
                shutil.rmtree(best_epoch_overlay_dir)

            shutil.copytree(epoch_overlay_dir, best_epoch_overlay_dir)
            print(f"Saved best epoch overlays to {best_epoch_overlay_dir}")

print("Done.")
print("Best average unseen polygon Dice:", best_unseen_dice)
print("Best checkpoint:", BEST_CKPT_PATH)
print("Metrics CSV:", METRICS_CSV)
