import os
import cv2
import copy
import random
import tifffile
import numpy as np
from PIL import Image
from pathlib import Path
from tqdm import tqdm

import torch
from torch import nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from transformers import Sam3Model, Sam3Processor


os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"


SEED = 42
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)

torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True
try:
    torch.set_float32_matmul_precision("high")
except Exception:
    pass

# CONFIG
DATA_ROOT = Path("./sam3/EMA/data/range_data_split")

TRAIN_IMAGES_DIR = DATA_ROOT / "train" / "images"
TRAIN_BOXES_DIR  = DATA_ROOT / "train" / "boxes"

VAL_IMAGES_DIR   = DATA_ROOT / "val" / "images"
VAL_BOXES_DIR    = DATA_ROOT / "val" / "boxes"
VAL_MASKS_DIR    = DATA_ROOT / "val" / "masks"

TEST_IMAGES_DIR  = DATA_ROOT / "test" / "images"
TEST_BOXES_DIR   = DATA_ROOT / "test" / "boxes"
TEST_MASKS_DIR   = DATA_ROOT / "test" / "masks"

OUT_DIR = Path("./sam3_box_supervised_range")
OUT_DIR.mkdir(parents=True, exist_ok=True)

VAL_OVERLAY_DIR = OUT_DIR / "val_overlays"
VAL_OVERLAY_DIR.mkdir(parents=True, exist_ok=True)

TEST_OVERLAY_DIR = OUT_DIR / "test_overlays"
TEST_OVERLAY_DIR.mkdir(parents=True, exist_ok=True)

PROMPT_ENSEMBLES = [
    "thin crack line on pavement surface",
    "elongated irregular crack on road pavement",
    "connected pavement crack structure",
]

SOFT_CLIP_SCALE = 1.10

TEACHER_BIN_T = 0.45
PRED_BIN_T    = 0.55

LR_STUDENT = 1.5e-4
LR_ADAPTER = 1.5e-4
WEIGHT_DECAY = 0.001

EMA_DECAY = 0.995

LAMBDA_PSEUDO_BCE  = 1.0
LAMBDA_PSEUDO_DICE = 1.0
LAMBDA_OUTSIDE_BOX = 0.75
LAMBDA_INSIDE_BOX  = 0.25

EPOCHS = 50
EARLY_STOPPING_PATIENCE = 10
MIN_DELTA = 3e-4

BATCH_SIZE = 1
NUM_WORKERS = 4
MAX_STEPS_PER_EPOCH = 500

SAVE_EVERY_EPOCH = False
SAVE_BEST_MODEL = True
SAVE_BEST_AS_WEIGHTS_ONLY = True
BEST_MODEL_NAME = "best_model_by_val_dice.pth"

USE_AMP = True
USE_EMA_TEACHER = True

MIN_TGT_PIXELS = 10

FORCE_SINGLE_BOX = True
EXPECTED_FUSED_CHANNELS = 6
UNFREEZE_LAST_N_ENCODER_BLOCKS = 2

VALID_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp", ".npy"}

SAVE_VAL_OVERLAYS = True
NUM_VAL_OVERLAYS_PER_EPOCH = 8

SAVE_TEST_OVERLAYS = True
NUM_TEST_OVERLAYS = 100

OVERLAY_ALPHA = 0.45


# SETUP
device = "cuda" if torch.cuda.is_available() else "cpu"
print("Device:", device)

processor = Sam3Processor.from_pretrained("facebook/sam3")

student = Sam3Model.from_pretrained("facebook/sam3").to(device).train()
teacher = Sam3Model.from_pretrained("facebook/sam3").to(device).eval()

teacher.load_state_dict(copy.deepcopy(student.state_dict()))
for p in teacher.parameters():
    p.requires_grad = False


# UNFREEZE: decoder + prompt + last encoder blocks
def unfreeze_last_encoder_layers_and_heads(model, num_encoder_blocks=2):
    for _, p in model.named_parameters():
        p.requires_grad = False

    trainable_count = 0

    head_keywords = ["mask_decoder", "prompt_encoder"]
    for n, p in model.named_parameters():
        if any(k in n for k in head_keywords):
            p.requires_grad = True
            trainable_count += p.numel()

    encoder_blocks = []

    for n, _ in model.named_parameters():
        if ("vision_encoder" in n) or ("image_encoder" in n):
            if ".layers." in n:
                prefix = n.split(".layers.")[0]
                idx = n.split(".layers.")[1].split(".")[0]
                if idx.isdigit():
                    encoder_blocks.append((f"{prefix}.layers.{idx}", int(idx)))
            elif ".blocks." in n:
                prefix = n.split(".blocks.")[0]
                idx = n.split(".blocks.")[1].split(".")[0]
                if idx.isdigit():
                    encoder_blocks.append((f"{prefix}.blocks.{idx}", int(idx)))

    encoder_blocks = sorted(set(encoder_blocks), key=lambda x: x[1])

    if len(encoder_blocks) > 0:
        selected_blocks = [name for name, _ in encoder_blocks[-num_encoder_blocks:]]
        print("Unfreezing encoder blocks:", selected_blocks)

        for n, p in model.named_parameters():
            if any(n.startswith(block_name) for block_name in selected_blocks):
                if not p.requires_grad:
                    p.requires_grad = True
                    trainable_count += p.numel()
    else:
        print("Could not find encoder blocks automatically. Using decoder/prompt only.")

    trainable_names = [n for n, p in model.named_parameters() if p.requires_grad]
    return trainable_count, trainable_names


n_train, trainable_names = unfreeze_last_encoder_layers_and_heads(
    student,
    num_encoder_blocks=UNFREEZE_LAST_N_ENCODER_BLOCKS
)

if n_train == 0:
    print("Fallback: freezing only earliest encoder and training the rest.")
    for _, p in student.named_parameters():
        p.requires_grad = True
    for n, p in student.named_parameters():
        if "vision_encoder" in n and (".layers.0." in n or ".blocks.0." in n):
            p.requires_grad = False

trainable_names = [n for n, p in student.named_parameters() if p.requires_grad]
print(f"Trainable parameter tensors: {len(trainable_names)}")
print("Sample trainables:", trainable_names[:30])

teacher_trainable = sum(p.numel() for p in teacher.parameters() if p.requires_grad)
student_trainable = sum(p.numel() for p in student.parameters() if p.requires_grad)
print("Teacher trainable params:", teacher_trainable)
print("Student trainable params:", student_trainable)


# 6 -> 3 ADAPTER
class FusedAdapter6to3(nn.Module):
    def __init__(self, in_ch=6, out_ch=3):
        super().__init__()
        self.proj = nn.Sequential(
            nn.Conv2d(in_ch, 16, kernel_size=1, bias=True),
            nn.GELU(),
            nn.Conv2d(16, out_ch, kernel_size=1, bias=True),
        )
        self.reset_parameters()

    def reset_parameters(self):
        with torch.no_grad():
            for m in self.modules():
                if isinstance(m, nn.Conv2d):
                    nn.init.zeros_(m.weight)
                    nn.init.zeros_(m.bias)

            conv1 = self.proj[0]
            conv2 = self.proj[2]

            for i in range(min(6, conv1.out_channels)):
                conv1.weight[i, i, 0, 0] = 1.0

            for i in range(min(3, conv2.out_channels)):
                conv2.weight[i, i, 0, 0] = 1.0

    def forward(self, x):
        return self.proj(x)


adapter = FusedAdapter6to3(in_ch=EXPECTED_FUSED_CHANNELS, out_ch=3).to(device).train()

opt_student = torch.optim.AdamW(
    [p for p in student.parameters() if p.requires_grad],
    lr=LR_STUDENT,
    weight_decay=WEIGHT_DECAY
)

opt_adapter = torch.optim.AdamW(
    adapter.parameters(),
    lr=LR_ADAPTER,
    weight_decay=WEIGHT_DECAY
)

scaler = torch.amp.GradScaler(enabled=(device == "cuda" and USE_AMP))


# utilities
def read_image_any(path: Path):
    suffix = path.suffix.lower()

    if suffix == ".npy":
        try:
            return np.load(path)
        except Exception as e:
            print(f"Failed np.load on {path}: {e}")
            return None

    if suffix in {".tif", ".tiff"}:
        try:
            return tifffile.imread(str(path))
        except Exception as e:
            print(f"Failed tifffile.imread on {path}: {e}")
            return None

    arr = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if arr is None:
        try:
            arr = np.array(Image.open(path))
        except Exception:
            return None

    if arr.ndim == 3 and arr.shape[2] == 3:
        arr = cv2.cvtColor(arr, cv2.COLOR_BGR2RGB)
    elif arr.ndim == 3 and arr.shape[2] == 4:
        arr = cv2.cvtColor(arr, cv2.COLOR_BGRA2RGBA)

    return arr


def to_float01_preserve_channels(arr: np.ndarray) -> np.ndarray:
    arr = np.asarray(arr)

    if arr.dtype == np.uint8:
        return arr.astype(np.float32) / 255.0

    arr = arr.astype(np.float32)
    if arr.size == 0:
        return arr

    mx = float(np.nanmax(arr))
    mn = float(np.nanmin(arr))

    if mn >= 0.0 and mx <= 1.0:
        return arr

    if mn >= 0.0 and mx <= 255.0:
        return arr / 255.0

    arr = np.clip(arr, 0.0, None)
    mx = float(np.nanmax(arr))
    if mx <= 1e-8:
        return np.zeros_like(arr, dtype=np.float32)
    return arr / mx


def normalize_to_uint8_single(arr: np.ndarray) -> np.ndarray:
    arr = np.asarray(arr).astype(np.float32)
    if arr.size == 0:
        return arr.astype(np.uint8)

    mn = float(np.nanmin(arr))
    mx = float(np.nanmax(arr))
    if mx - mn <= 1e-8:
        return np.zeros_like(arr, dtype=np.uint8)

    arr = (arr - mn) / (mx - mn)
    arr = np.clip(arr * 255.0, 0, 255).astype(np.uint8)
    return arr


def ensure_hwc(arr: np.ndarray) -> np.ndarray:
    arr = np.asarray(arr)

    if arr.ndim == 2:
        return arr[..., None]

    if arr.ndim != 3:
        raise ValueError(f"Unsupported image shape: {arr.shape}")

    if arr.shape[0] in {1, 3, EXPECTED_FUSED_CHANNELS} and arr.shape[-1] not in {1, 3, EXPECTED_FUSED_CHANNELS}:
        arr = np.transpose(arr, (1, 2, 0))

    return arr


def to_uint8_rgb_for_overlay(arr: np.ndarray) -> np.ndarray:
    arr = ensure_hwc(arr)
    c = arr.shape[2]

    if c >= 3:
        rgb = arr[:, :, :3]
        rgb = to_float01_preserve_channels(rgb)
        rgb = np.clip(rgb * 255.0, 0, 255).astype(np.uint8)
        return rgb

    if c == 1:
        gray = arr[:, :, 0]
        if gray.dtype != np.uint8:
            gray = normalize_to_uint8_single(gray)
        return cv2.cvtColor(gray, cv2.COLOR_GRAY2RGB)

    raise ValueError(f"Unsupported channels for overlay: {arr.shape}")


def load_input_image(path: Path):
    arr = read_image_any(path)
    if arr is None:
        return None, None, None, None, None, None

    arr = ensure_hwc(arr)
    H, W, C = arr.shape

    if C == EXPECTED_FUSED_CHANNELS:
        arr_f32 = to_float01_preserve_channels(arr)
        chw_f32 = torch.from_numpy(np.transpose(arr_f32, (2, 0, 1)).copy()).float()
        rgb_u8 = to_uint8_rgb_for_overlay(arr)
        gray_u8 = cv2.cvtColor(rgb_u8, cv2.COLOR_RGB2GRAY)
        input_mode = "fused6"
        return chw_f32, gray_u8, rgb_u8, H, W, input_mode

    if C == 3:
        arr_f32 = to_float01_preserve_channels(arr)
        chw_f32 = torch.from_numpy(np.transpose(arr_f32, (2, 0, 1)).copy()).float()
        rgb_u8 = to_uint8_rgb_for_overlay(arr)
        gray_u8 = cv2.cvtColor(rgb_u8, cv2.COLOR_RGB2GRAY)
        input_mode = "rgb3"
        return chw_f32, gray_u8, rgb_u8, H, W, input_mode

    if C == 1:
        gray = arr[:, :, 0]
        if gray.dtype != np.uint8:
            gray_u8 = normalize_to_uint8_single(gray)
            gray_f32 = gray_u8.astype(np.float32) / 255.0
        else:
            gray_u8 = gray
            gray_f32 = gray.astype(np.float32) / 255.0

        rgb_u8 = cv2.cvtColor(gray_u8, cv2.COLOR_GRAY2RGB)
        rgb_f32 = rgb_u8.astype(np.float32) / 255.0
        chw_f32 = torch.from_numpy(np.transpose(rgb_f32, (2, 0, 1)).copy()).float()
        input_mode = "gray1"
        return chw_f32, gray_u8, rgb_u8, H, W, input_mode

    raise ValueError(
        f"Expected 1, 3, or {EXPECTED_FUSED_CHANNELS} channels, got shape {arr.shape} for {path}"
    )


def load_mask_any(path: Path):
    arr = read_image_any(path)
    if arr is None:
        return None

    arr = np.asarray(arr)

    if arr.ndim == 3:
        arr = arr[:, :, 0]

    if arr.dtype != np.uint8:
        arr = np.clip(arr, 0, None)
        mx = float(np.nanmax(arr)) if arr.size > 0 else 0.0
        if mx <= 1.0:
            arr = (arr * 255.0).astype(np.uint8)
        else:
            arr = np.clip(arr, 0, 255).astype(np.uint8)

    if arr.max() > 1:
        arr = (arr > 127).astype(np.uint8)
    else:
        arr = (arr > 0).astype(np.uint8)

    return arr


def find_matching_mask(mask_dir: Path, stem: str):
    for ext in [".png", ".bmp", ".jpg", ".jpeg", ".tif", ".tiff", ".webp", ".npy"]:
        p = mask_dir / f"{stem}{ext}"
        if p.exists():
            return p
    return None


def yolo_bbox_line_to_xyxy(line: str, W: int, H: int):
    p = line.strip().split()
    if len(p) < 5:
        return None

    _ = int(float(p[0]))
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

    return [x1, y1, x2, y2]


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


def make_box_mask(H_img, W_img, box_xyxy):
    x1, y1, x2, y2 = map(int, box_xyxy)
    m = np.zeros((H_img, W_img), dtype=np.float32)
    m[y1:y2 + 1, x1:x2 + 1] = 1.0
    return m


def make_box_mask_model_space(H_img, W_img, box_xyxy, size_hw, device="cpu"):
    m = make_box_mask(H_img, W_img, box_xyxy)
    t = torch.from_numpy(m)[None, None].to(device)
    t = F.interpolate(t, size=size_hw, mode="nearest")[0, 0]
    return t


@torch.no_grad()
def update_ema_teacher(student_model, teacher_model, decay=0.999):
    sdict = student_model.state_dict()
    tdict = teacher_model.state_dict()
    for k in tdict.keys():
        if tdict[k].dtype.is_floating_point:
            tdict[k].mul_(decay).add_(sdict[k], alpha=1.0 - decay)
        else:
            tdict[k].copy_(sdict[k])


def ensure_rgb_uint8(arr):
    arr = np.asarray(arr)
    if arr.ndim == 2:
        return np.stack([arr, arr, arr], axis=-1).astype(np.uint8)
    if arr.ndim == 3 and arr.shape[2] >= 3:
        return arr[:, :, :3].astype(np.uint8)
    raise ValueError(f"Unsupported image shape for overlay: {arr.shape}")


def overlay_mask_on_image(image_rgb, mask01, color=(255, 0, 0), alpha=0.45):
    image_rgb = ensure_rgb_uint8(image_rgb).copy()
    mask = (mask01 > 0).astype(np.uint8)

    overlay = image_rgb.copy()
    overlay[mask > 0] = color

    out = cv2.addWeighted(overlay, alpha, image_rgb, 1 - alpha, 0)
    return out


def draw_box(image_rgb, box_xyxy, color=(0, 255, 0), thickness=2):
    img = image_rgb.copy()
    x1, y1, x2, y2 = map(int, box_xyxy)
    cv2.rectangle(img, (x1, y1), (x2, y2), color, thickness)
    return img


def resize_mask_to_image_space(mask_model, H, W, thresh=0.5):
    t = torch.from_numpy(mask_model.astype(np.float32))[None, None]
    t = F.interpolate(t, size=(H, W), mode="bilinear", align_corners=False)[0, 0]
    return (t.numpy() > thresh).astype(np.uint8)


def compute_segmentation_metrics(pred, gt, eps=1e-8):
    pred = pred.astype(bool)
    gt = gt.astype(bool)

    tp = np.logical_and(pred, gt).sum()
    tn = np.logical_and(~pred, ~gt).sum()
    fp = np.logical_and(pred, ~gt).sum()
    fn = np.logical_and(~pred, gt).sum()

    dice = (2 * tp) / (2 * tp + fp + fn + eps)
    iou = tp / (tp + fp + fn + eps)
    precision = tp / (tp + fp + eps)
    recall = tp / (tp + fn + eps)
    accuracy = (tp + tn) / (tp + tn + fp + fn + eps)

    return {
        "dice": float(dice),
        "iou": float(iou),
        "precision": float(precision),
        "recall": float(recall),
        "accuracy": float(accuracy),
        "tp": int(tp),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
    }


def save_prediction_overlay(base_path, img_rgb, gt_box, gt_mask, pred_mask):
    base = ensure_rgb_uint8(img_rgb)
    boxed = draw_box(base, gt_box, color=(0, 255, 0), thickness=2)

    gt_overlay = overlay_mask_on_image(boxed, gt_mask, color=(255, 0, 0), alpha=OVERLAY_ALPHA)
    pred_overlay = overlay_mask_on_image(boxed, pred_mask, color=(0, 0, 255), alpha=OVERLAY_ALPHA)

    err = boxed.copy()
    tp = (gt_mask > 0) & (pred_mask > 0)
    fp = (gt_mask == 0) & (pred_mask > 0)
    fn = (gt_mask > 0) & (pred_mask == 0)

    err[tp] = (0, 255, 0)
    err[fp] = (255, 0, 0)
    err[fn] = (255, 255, 0)
    err = cv2.addWeighted(err, OVERLAY_ALPHA, boxed, 1 - OVERLAY_ALPHA, 0)

    combined = np.concatenate([boxed, gt_overlay, pred_overlay, err], axis=1)
    cv2.imwrite(str(base_path), cv2.cvtColor(combined, cv2.COLOR_RGB2BGR))


# LOSS FUNCTIONS
def dice_loss_from_logits(logits, targets, eps=1e-6):
    probs = torch.sigmoid(logits)
    inter = (probs * targets).sum(dim=(1, 2))
    union = probs.sum(dim=(1, 2)) + targets.sum(dim=(1, 2))
    dice = (2 * inter + eps) / (union + eps)
    return 1.0 - dice.mean()


def outside_box_loss_from_logits(logits, boxmask):
    probs = torch.sigmoid(logits)
    outside = 1.0 - boxmask
    return (probs * outside).mean()


def inside_box_presence_loss_from_logits(logits, boxmask):
    probs = torch.sigmoid(logits)
    inside_prob = (probs * boxmask).sum(dim=(1, 2)) / (boxmask.sum(dim=(1, 2)) + 1e-6)
    return (-torch.log(inside_prob + 1e-6)).mean()


# PIXEL VALUE PREP
def get_processor_norm():
    ip = processor.image_processor
    mean = getattr(ip, "image_mean", [0.485, 0.456, 0.406])
    std  = getattr(ip, "image_std",  [0.229, 0.224, 0.225])

    mean = torch.tensor(mean, dtype=torch.float32, device=device).view(1, 3, 1, 1)
    std  = torch.tensor(std,  dtype=torch.float32, device=device).view(1, 3, 1, 1)
    return mean, std


PIXEL_MEAN, PIXEL_STD = get_processor_norm()


def normalize_tensor_to_unit_range(x: torch.Tensor) -> torch.Tensor:
    mn = x.amin(dim=(-2, -1), keepdim=True)
    mx = x.amax(dim=(-2, -1), keepdim=True)
    return torch.where((mx - mn) > 1e-8, (x - mn) / (mx - mn), torch.zeros_like(x))


def build_sam3_inputs(input_chw_f32, input_mode, prompt_text, prompt_box):
    if input_mode == "fused6":
        fused = input_chw_f32[None].to(device)

        rgb_proxy = np.transpose(input_chw_f32[:3].cpu().numpy(), (1, 2, 0))
        rgb_proxy = np.clip(rgb_proxy * 255.0, 0, 255).astype(np.uint8)
        pil_proxy = Image.fromarray(rgb_proxy, mode="RGB")

        proc = processor(
            images=pil_proxy,
            text=prompt_text,
            input_boxes=[[prompt_box]],
            input_boxes_labels=[[1]],
            return_tensors="pt",
        )

        target_hw = tuple(proc["pixel_values"].shape[-2:])

        adapted = adapter(fused)
        adapted = normalize_tensor_to_unit_range(adapted)
        adapted = F.interpolate(adapted, size=target_hw, mode="bilinear", align_corners=False)
        adapted = (adapted - PIXEL_MEAN) / PIXEL_STD

        proc["pixel_values"] = adapted
        proc = {k: v.to(device) if torch.is_tensor(v) else v for k, v in proc.items()}
        return proc

    rgb = input_chw_f32
    rgb_np = np.transpose(rgb.cpu().numpy(), (1, 2, 0))
    rgb_np = np.clip(rgb_np * 255.0, 0, 255).astype(np.uint8)
    pil_img = Image.fromarray(rgb_np, mode="RGB")

    proc = processor(
        images=pil_img,
        text=prompt_text,
        input_boxes=[[prompt_box]],
        input_boxes_labels=[[1]],
        return_tensors="pt",
    )
    proc = {k: v.to(device) if torch.is_tensor(v) else v for k, v in proc.items()}
    return proc


# SAM3 CANDIDATE SELECTION
def select_best_candidate_by_sam3(mask_logits, pred_logits):
    if pred_logits.ndim == 0:
        return 0
    return int(torch.argmax(pred_logits).item())


# DATASET
class TrainBoxDataset(Dataset):
    def __init__(self, images_dir: Path, boxes_dir: Path, split_name="train"):
        self.items = []
        self.images_dir = Path(images_dir)
        self.boxes_dir = Path(boxes_dir)
        self.split_name = split_name

        if not self.images_dir.exists():
            print(f"[{split_name}] images folder missing: {self.images_dir}")
            return

        if not self.boxes_dir.exists():
            print(f"[{split_name}] boxes folder missing: {self.boxes_dir}")
            return

        all_imgs = sorted([p for p in self.images_dir.iterdir() if p.suffix.lower() in VALID_EXTS])

        for img_path in all_imgs:
            lab_path = self.boxes_dir / (img_path.stem + ".txt")
            if lab_path.exists():
                self.items.append((img_path, lab_path))

        print(f"[{split_name}] images loaded with labels: {len(self.items)}")

    def __len__(self):
        return len(self.items)

    def __getitem__(self, idx):
        img_path, lab_path = self.items[idx]

        input_chw_f32, gray_u8, rgb_u8, H, W, input_mode = load_input_image(img_path)
        if input_chw_f32 is None:
            print(f"Skipping unreadable image: {img_path}")
            return None

        lines = [ln for ln in lab_path.read_text().splitlines() if ln.strip()]
        if len(lines) == 0:
            return None

        if FORCE_SINGLE_BOX:
            lines = lines[:1]

        gt_box = yolo_bbox_line_to_xyxy(lines[0], W, H)
        if gt_box is None:
            return None

        prompt_box = expand_box_xyxy(gt_box, W, H, scale=SOFT_CLIP_SCALE)

        return {
            "img_path": str(img_path),
            "img_stem": img_path.stem,
            "input_chw_f32": input_chw_f32,
            "input_mode": input_mode,
            "gray_u8": gray_u8,
            "rgb_u8": rgb_u8,
            "H": H,
            "W": W,
            "gt_box": gt_box,
            "prompt_box": prompt_box,
        }


class BoxMaskDataset(Dataset):
    def __init__(self, images_dir: Path, boxes_dir: Path, masks_dir: Path, split_name="eval"):
        self.items = []
        self.images_dir = Path(images_dir)
        self.boxes_dir = Path(boxes_dir)
        self.masks_dir = Path(masks_dir)
        self.split_name = split_name

        if not self.images_dir.exists():
            print(f"[{split_name}] images folder missing: {self.images_dir}")
            return

        if not self.boxes_dir.exists():
            print(f"[{split_name}] boxes folder missing: {self.boxes_dir}")
            return

        if not self.masks_dir.exists():
            print(f"[{split_name}] masks folder missing: {self.masks_dir}")
            return

        all_imgs = sorted([p for p in self.images_dir.iterdir() if p.suffix.lower() in VALID_EXTS])

        for img_path in all_imgs:
            box_path = self.boxes_dir / (img_path.stem + ".txt")
            mask_path = find_matching_mask(self.masks_dir, img_path.stem)
            if box_path.exists() and mask_path is not None:
                self.items.append((img_path, box_path, mask_path))

        print(f"[{split_name}] images loaded with labels + GT masks: {len(self.items)}")

    def __len__(self):
        return len(self.items)

    def __getitem__(self, idx):
        img_path, box_path, mask_path = self.items[idx]

        input_chw_f32, gray_u8, rgb_u8, H, W, input_mode = load_input_image(img_path)
        if input_chw_f32 is None:
            print(f"Skipping unreadable image: {img_path}")
            return None

        gt_mask = load_mask_any(mask_path)
        if gt_mask is None:
            print(f"Skipping unreadable mask: {mask_path}")
            return None

        lines = [ln for ln in box_path.read_text().splitlines() if ln.strip()]
        if len(lines) == 0:
            return None

        if FORCE_SINGLE_BOX:
            lines = lines[:1]

        gt_box = yolo_bbox_line_to_xyxy(lines[0], W, H)
        if gt_box is None:
            return None

        if gt_mask.shape != (H, W):
            gt_mask = cv2.resize(gt_mask.astype(np.uint8), (W, H), interpolation=cv2.INTER_NEAREST)

        prompt_box = expand_box_xyxy(gt_box, W, H, scale=SOFT_CLIP_SCALE)

        return {
            "img_path": str(img_path),
            "img_stem": img_path.stem,
            "input_chw_f32": input_chw_f32,
            "input_mode": input_mode,
            "gray_u8": gray_u8,
            "rgb_u8": rgb_u8,
            "gt_mask": gt_mask.astype(np.uint8),
            "H": H,
            "W": W,
            "gt_box": gt_box,
            "prompt_box": prompt_box,
        }


def collate_fn(batch):
    return [b for b in batch if b is not None]


train_ds = TrainBoxDataset(TRAIN_IMAGES_DIR, TRAIN_BOXES_DIR, split_name="train")
val_ds   = BoxMaskDataset(VAL_IMAGES_DIR, VAL_BOXES_DIR, VAL_MASKS_DIR, split_name="val")
test_ds  = BoxMaskDataset(TEST_IMAGES_DIR, TEST_BOXES_DIR, TEST_MASKS_DIR, split_name="test")

train_dl = DataLoader(
    train_ds,
    batch_size=BATCH_SIZE,
    shuffle=True,
    num_workers=NUM_WORKERS,
    collate_fn=collate_fn
)

val_dl = DataLoader(
    val_ds,
    batch_size=1,
    shuffle=False,
    num_workers=max(0, NUM_WORKERS // 2),
    collate_fn=collate_fn
)

test_dl = DataLoader(
    test_ds,
    batch_size=1,
    shuffle=False,
    num_workers=max(0, NUM_WORKERS // 2),
    collate_fn=collate_fn
)

print("Train images used for training:", len(train_ds))
print("Val images used for validation:", len(val_ds))
print("Test images used for testing:", len(test_ds))



# TEACHER PROMPT SELECTION
def teacher_select_best_prompt(input_chw_f32, input_mode, prompt_box):
    best = None

    for text_prompt in PROMPT_ENSEMBLES:
        inputs = build_sam3_inputs(
            input_chw_f32=input_chw_f32,
            input_mode=input_mode,
            prompt_text=text_prompt,
            prompt_box=prompt_box,
        )

        with torch.no_grad():
            out_t = teacher(**inputs)
            t_masks = out_t.pred_masks[0]
            t_plog  = out_t.pred_logits[0]

            idx_t = select_best_candidate_by_sam3(t_masks, t_plog)
            top_score = float(t_plog[idx_t].item()) if t_plog.ndim > 0 else float(t_plog.item())

        if (best is None) or (top_score > best["top_score"]):
            best = {
                "top_score": top_score,
                "prompt": text_prompt,
                "t_masks": t_masks,
                "t_plog": t_plog,
                "idx_t": idx_t,
            }

    return best


# EVALUATION
@torch.no_grad()
def run_eval_epoch(eval_loader, epoch, split_name="val", save_overlays=True, overlay_dir=None, max_overlays=8):
    student.eval()
    teacher.eval()
    adapter.eval()

    rows = []
    saved_overlay_count = 0

    if overlay_dir is not None and save_overlays:
        overlay_dir.mkdir(parents=True, exist_ok=True)

    pbar = tqdm(eval_loader, desc=f"{split_name.capitalize()} {epoch}", leave=False)

    for batch in pbar:
        if not batch:
            continue

        b = batch[0]

        input_chw_f32 = b["input_chw_f32"]
        input_mode = b["input_mode"]
        rgb_u8 = b["rgb_u8"]
        gt_mask = b["gt_mask"]
        H, W = b["H"], b["W"]
        gt_box = b["gt_box"]
        prompt_box = b["prompt_box"]
        img_stem = b["img_stem"]

        sel = teacher_select_best_prompt(
            input_chw_f32=input_chw_f32,
            input_mode=input_mode,
            prompt_box=prompt_box,
        )
        if sel is None:
            continue

        chosen_prompt = sel["prompt"]

        inputs = build_sam3_inputs(
            input_chw_f32=input_chw_f32,
            input_mode=input_mode,
            prompt_text=chosen_prompt,
            prompt_box=prompt_box,
        )

        out_s = student(**inputs)
        s_masks = out_s.pred_masks[0]
        s_plog  = out_s.pred_logits[0]

        idx_s = select_best_candidate_by_sam3(s_masks, s_plog)
        s_prob_model = torch.sigmoid(s_masks[idx_s]).detach().cpu().numpy().astype(np.float32)

        pred_mask = resize_mask_to_image_space(s_prob_model, H, W, thresh=PRED_BIN_T)
        metrics = compute_segmentation_metrics(pred_mask, gt_mask)

        rows.append({
            "image": img_stem,
            "prompt": chosen_prompt,
            **metrics
        })

        if save_overlays and overlay_dir is not None and saved_overlay_count < max_overlays:
            save_prediction_overlay(
                base_path=overlay_dir / f"{saved_overlay_count:04d}_{img_stem}.png",
                img_rgb=rgb_u8,
                gt_box=gt_box,
                gt_mask=gt_mask,
                pred_mask=pred_mask
            )
            saved_overlay_count += 1

        pbar.set_postfix({
            "dice": f"{metrics['dice']:.4f}",
            "saved": saved_overlay_count,
        })

    if len(rows) == 0:
        return {
            "split": split_name,
            "count": 0,
            "dice": 0.0,
            "iou": 0.0,
            "precision": 0.0,
            "recall": 0.0,
            "accuracy": 0.0,
            "rows": rows,
        }

    summary = {
        "split": split_name,
        "count": len(rows),
        "dice": float(np.mean([r["dice"] for r in rows])),
        "iou": float(np.mean([r["iou"] for r in rows])),
        "precision": float(np.mean([r["precision"] for r in rows])),
        "recall": float(np.mean([r["recall"] for r in rows])),
        "accuracy": float(np.mean([r["accuracy"] for r in rows])),
        "rows": rows,
    }
    return summary


# TRAINING
best_val_dice = -1.0
best_epoch = -1
epochs_without_improvement = 0

for epoch in range(1, EPOCHS + 1):
    student.train()
    adapter.train()
    teacher.eval()

    pbar = tqdm(train_dl, desc=f"Epoch {epoch}/{EPOCHS}")

    epoch_loss_sum = 0.0
    epoch_loss_count = 0
    step = 0

    for batch in pbar:
        if not batch:
            continue

        b = batch[0]

        input_chw_f32 = b["input_chw_f32"]
        input_mode = b["input_mode"]
        H, W = b["H"], b["W"]
        gt_box = b["gt_box"]
        prompt_box = b["prompt_box"]

        opt_student.zero_grad(set_to_none=True)
        opt_adapter.zero_grad(set_to_none=True)

        sel = teacher_select_best_prompt(
            input_chw_f32=input_chw_f32,
            input_mode=input_mode,
            prompt_box=prompt_box,
        )
        if sel is None:
            continue

        chosen_prompt = sel["prompt"]
        t_masks = sel["t_masks"]
        idx_t = sel["idx_t"]

        with torch.no_grad():
            size_hw = tuple(t_masks.shape[-2:])
            boxmask_model = make_box_mask_model_space(H, W, gt_box, size_hw=size_hw, device=device)

            t_prob = torch.sigmoid(t_masks[idx_t])
            t_bin = (t_prob > TEACHER_BIN_T).float() * boxmask_model

            if t_bin.sum().item() < MIN_TGT_PIXELS:
                continue

        inputs = build_sam3_inputs(
            input_chw_f32=input_chw_f32,
            input_mode=input_mode,
            prompt_text=chosen_prompt,
            prompt_box=prompt_box,
        )

        with torch.amp.autocast(device_type="cuda", enabled=(device == "cuda" and USE_AMP)):
            out_s = student(**inputs)
            s_masks = out_s.pred_masks[0]
            s_plog  = out_s.pred_logits[0]

            idx_s = select_best_candidate_by_sam3(s_masks, s_plog)
            s_logit = s_masks[idx_s]

            bce = F.binary_cross_entropy_with_logits(s_logit[None], t_bin[None])
            dice = dice_loss_from_logits(s_logit[None], t_bin[None])

            outloss = outside_box_loss_from_logits(s_logit[None], boxmask_model[None])
            inloss  = inside_box_presence_loss_from_logits(s_logit[None], boxmask_model[None])

            total_loss = (
                LAMBDA_PSEUDO_BCE  * bce +
                LAMBDA_PSEUDO_DICE * dice +
                LAMBDA_OUTSIDE_BOX * outloss +
                LAMBDA_INSIDE_BOX  * inloss
            )

        scaler.scale(total_loss).backward()

        student_has_grad = any((p.grad is not None) for p in student.parameters() if p.requires_grad)
        adapter_has_grad = any((p.grad is not None) for p in adapter.parameters())

        if device == "cuda" and USE_AMP:
            if student_has_grad:
                scaler.step(opt_student)
            if adapter_has_grad:
                scaler.step(opt_adapter)
            scaler.update()
        else:
            if student_has_grad:
                opt_student.step()
            if adapter_has_grad:
                opt_adapter.step()

        if USE_EMA_TEACHER:
            update_ema_teacher(student, teacher, decay=EMA_DECAY)

        step += 1
        epoch_loss_sum += float(total_loss.item())
        epoch_loss_count += 1

        pbar.set_postfix({
            "L": f"{total_loss.item():.4f}",
            "best_dice": f"{best_val_dice:.4f}" if best_val_dice >= 0 else "None",
            "pat": f"{epochs_without_improvement}/{EARLY_STOPPING_PATIENCE}",
        })

        if MAX_STEPS_PER_EPOCH is not None and step >= MAX_STEPS_PER_EPOCH:
            break

    if epoch_loss_count > 0:
        epoch_avg_loss = epoch_loss_sum / epoch_loss_count
    else:
        epoch_avg_loss = float("inf")

    print(f"Epoch {epoch} train | avg_total_loss={epoch_avg_loss:.6f}")

    val_epoch_overlay_dir = VAL_OVERLAY_DIR / f"epoch_{epoch:03d}"
    val_summary = run_eval_epoch(
        val_dl,
        epoch,
        split_name="val",
        save_overlays=SAVE_VAL_OVERLAYS,
        overlay_dir=val_epoch_overlay_dir,
        max_overlays=NUM_VAL_OVERLAYS_PER_EPOCH
    )

    print(
        f"Epoch {epoch} val   | "
        f"dice={val_summary['dice']:.6f}, "
        f"iou={val_summary['iou']:.6f}, "
        f"precision={val_summary['precision']:.6f}, "
        f"recall={val_summary['recall']:.6f}, "
        f"accuracy={val_summary['accuracy']:.6f}, "
        f"used={val_summary['count']}"
    )

    if SAVE_EVERY_EPOCH:
        ckpt = {
            "epoch": epoch,
            "train_avg_loss": epoch_avg_loss,
            "val_count": val_summary["count"],
            "val_dice": val_summary["dice"],
            "val_iou": val_summary["iou"],
            "val_precision": val_summary["precision"],
            "val_recall": val_summary["recall"],
            "val_accuracy": val_summary["accuracy"],
            "student_state_dict": student.state_dict(),
            "teacher_state_dict": teacher.state_dict(),
            "adapter_state_dict": adapter.state_dict(),
            "opt_student": opt_student.state_dict(),
            "opt_adapter": opt_adapter.state_dict(),
            "config": {
                "SOFT_CLIP_SCALE": SOFT_CLIP_SCALE,
                "TEACHER_BIN_T": TEACHER_BIN_T,
                "PRED_BIN_T": PRED_BIN_T,
                "LR_STUDENT": LR_STUDENT,
                "LR_ADAPTER": LR_ADAPTER,
                "WEIGHT_DECAY": WEIGHT_DECAY,
                "EMA_DECAY": EMA_DECAY,
                "LAMBDA_OUTSIDE_BOX": LAMBDA_OUTSIDE_BOX,
                "LAMBDA_INSIDE_BOX": LAMBDA_INSIDE_BOX,
                "UNFREEZE_LAST_N_ENCODER_BLOCKS": UNFREEZE_LAST_N_ENCODER_BLOCKS,
                "BEST_CANDIDATE_SELECTION": "sam3_pred_logits",
            }
        }
        path = OUT_DIR / f"sam3_epoch{epoch}.pt"
        torch.save(ckpt, path)
        print("Saved epoch checkpoint:", path)

    improved = val_summary["count"] > 0 and ((val_summary["dice"] - best_val_dice) > MIN_DELTA)

    if SAVE_BEST_MODEL and improved:
        best_val_dice = val_summary["dice"]
        best_epoch = epoch
        epochs_without_improvement = 0

        best_path = OUT_DIR / BEST_MODEL_NAME

        if SAVE_BEST_AS_WEIGHTS_ONLY:
            best_ckpt = {
                "best_epoch": best_epoch,
                "best_val_dice": best_val_dice,
                "best_val_iou": val_summary["iou"],
                "student_state_dict": student.state_dict(),
                "teacher_state_dict": teacher.state_dict(),
                "adapter_state_dict": adapter.state_dict(),
                "config": {
                    "SOFT_CLIP_SCALE": SOFT_CLIP_SCALE,
                    "TEACHER_BIN_T": TEACHER_BIN_T,
                    "PRED_BIN_T": PRED_BIN_T,
                    "LR_STUDENT": LR_STUDENT,
                    "LR_ADAPTER": LR_ADAPTER,
                    "WEIGHT_DECAY": WEIGHT_DECAY,
                    "EMA_DECAY": EMA_DECAY,
                    "LAMBDA_OUTSIDE_BOX": LAMBDA_OUTSIDE_BOX,
                    "LAMBDA_INSIDE_BOX": LAMBDA_INSIDE_BOX,
                    "UNFREEZE_LAST_N_ENCODER_BLOCKS": UNFREEZE_LAST_N_ENCODER_BLOCKS,
                    "BEST_CANDIDATE_SELECTION": "sam3_pred_logits",
                }
            }
        else:
            best_ckpt = {
                "best_epoch": best_epoch,
                "best_val_dice": best_val_dice,
                "best_val_iou": val_summary["iou"],
                "student_state_dict": student.state_dict(),
                "teacher_state_dict": teacher.state_dict(),
                "adapter_state_dict": adapter.state_dict(),
                "opt_student": opt_student.state_dict(),
                "opt_adapter": opt_adapter.state_dict(),
                "config": {
                    "SOFT_CLIP_SCALE": SOFT_CLIP_SCALE,
                    "TEACHER_BIN_T": TEACHER_BIN_T,
                    "PRED_BIN_T": PRED_BIN_T,
                    "LR_STUDENT": LR_STUDENT,
                    "LR_ADAPTER": LR_ADAPTER,
                    "WEIGHT_DECAY": WEIGHT_DECAY,
                    "EMA_DECAY": EMA_DECAY,
                    "LAMBDA_OUTSIDE_BOX": LAMBDA_OUTSIDE_BOX,
                    "LAMBDA_INSIDE_BOX": LAMBDA_INSIDE_BOX,
                    "UNFREEZE_LAST_N_ENCODER_BLOCKS": UNFREEZE_LAST_N_ENCODER_BLOCKS,
                    "BEST_CANDIDATE_SELECTION": "sam3_pred_logits",
                }
            }

        torch.save(best_ckpt, best_path)
        print(f"New best model saved: {best_path} | best_val_dice={best_val_dice:.6f}")

    else:
        epochs_without_improvement += 1
        print(
            f"No validation Dice improvement for {epochs_without_improvement} epoch(s). "
            f"Best val Dice: {best_val_dice:.6f} at epoch {best_epoch}"
        )

        if epochs_without_improvement >= EARLY_STOPPING_PATIENCE:
            print(
                f"Early stopping triggered at epoch {epoch}. "
                f"No improvement in val Dice for {EARLY_STOPPING_PATIENCE} consecutive epochs."
            )
            break

    if torch.cuda.is_available():
        torch.cuda.empty_cache()

print(f"Done training. Best epoch: {best_epoch}, Best val Dice: {best_val_dice:.6f}")
print(f"Validation overlays saved under: {VAL_OVERLAY_DIR}")


# LOAD BEST MODEL FOR TESTING
best_model_path = OUT_DIR / BEST_MODEL_NAME
if not best_model_path.exists():
    raise FileNotFoundError(f"Best model not found: {best_model_path}")

best_ckpt = torch.load(best_model_path, map_location=device)

student.load_state_dict(best_ckpt["student_state_dict"])
teacher.load_state_dict(best_ckpt["teacher_state_dict"])
adapter.load_state_dict(best_ckpt["adapter_state_dict"])

student.eval()
teacher.eval()
adapter.eval()

print(f"Loaded best model from: {best_model_path}")
print(f"Best epoch from checkpoint: {best_ckpt.get('best_epoch', 'N/A')}")
print(f"Best val Dice from checkpoint: {best_ckpt.get('best_val_dice', 'N/A')}")


# FINAL TEST EVALUATION
test_summary = run_eval_epoch(
    test_dl,
    epoch=best_ckpt.get("best_epoch", 999),
    split_name="test",
    save_overlays=SAVE_TEST_OVERLAYS,
    overlay_dir=TEST_OVERLAY_DIR,
    max_overlays=NUM_TEST_OVERLAYS
)

print("\n==================== FINAL TEST REPORT ====================")
print(f"Test samples used : {test_summary['count']}")
print(f"Test Dice         : {test_summary['dice']:.6f}")
print(f"Test IoU          : {test_summary['iou']:.6f}")
print(f"Test Precision    : {test_summary['precision']:.6f}")
print(f"Test Recall       : {test_summary['recall']:.6f}")
print(f"Test Accuracy     : {test_summary['accuracy']:.6f}")

print(f"Test overlays saved under: {TEST_OVERLAY_DIR}")