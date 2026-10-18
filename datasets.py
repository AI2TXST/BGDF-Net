import json
from pathlib import Path

import cv2
import numpy as np

from model import GENERIC_CRACK_CLASS_ID

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}


def find_matching_image(directory, stem, suffix=""):
    if directory is None:
        return None

    directory = Path(directory)
    if not directory.exists():
        return None

    for extension in IMAGE_EXTENSIONS:
        candidate = directory / f"{stem}{suffix}{extension}"
        if candidate.exists():
            return candidate

    return None


def validate_spec(spec):
    required = {"name", "split", "images", "boxes", "annotation_type", "class_mode", "modality"}
    missing = required - set(spec)
    if missing:
        raise ValueError(f"Dataset entry is missing required keys: {sorted(missing)}")

    annotation_type = str(spec["annotation_type"]).lower()
    if annotation_type not in {"none", "polygon", "mask"}:
        raise ValueError(f"{spec['name']}: annotation_type must be none, polygon, or mask")

    class_mode = str(spec["class_mode"]).lower()
    if class_mode not in {"multiclass", "binary"}:
        raise ValueError(f"{spec['name']}: class_mode must be multiclass or binary")

    modality = str(spec["modality"]).lower()
    if modality not in {"both", "intensity", "range"}:
        raise ValueError(f"{spec['name']}: modality must be both, intensity, or range")

    preprocess_mode = str(
        spec.get("preprocess_mode", ("pad" if str(spec["name"]).upper() == "ACP" else "resize"))
    ).lower()

    if preprocess_mode not in {"dynamic_pad", "pad", "resize"}:
        raise ValueError(f"{spec['name']}: preprocess_mode must be dynamic_pad, pad, or resize")

    if preprocess_mode in {"pad", "resize"}:
        target_size = int(spec.get("target_size", 640))
        if target_size <= 0:
            raise ValueError(f"{spec['name']}: target_size must be positive")

    pad_multiple = int(spec.get("pad_multiple", 16))
    if pad_multiple <= 0:
        raise ValueError(f"{spec['name']}: pad_multiple must be positive")

    channel_mode = str(spec.get("channel_mode", "rgb")).lower()
    if channel_mode not in {"rgb", "grayscale_repeat"}:
        raise ValueError(f"{spec['name']}: channel_mode must be rgb or grayscale_repeat")

    split = str(spec["split"]).lower()
    if split not in {"train", "val"}:
        raise ValueError(f"{spec['name']}: split must be train or val; use predefined folders instead of pool entries")

    if annotation_type != "none" and not spec.get("annotations"):
        raise ValueError(f"{spec['name']}: annotations path is required for annotation_type={annotation_type}")

    if split == "val" and annotation_type == "none":
        raise ValueError(f"{spec['name']}: validation entries require GT annotations")


def discover_source_items(spec, binary_class_id_override=None):
    validate_spec(spec)
    dataset_name = str(spec["name"])
    split = str(spec["split"]).lower()
    images_dir = Path(spec["images"])
    boxes_dir = Path(spec["boxes"])
    range_dir = Path(spec["range_images"]) if spec.get("range_images") else None
    annotation_type = str(spec["annotation_type"]).lower()
    annotations_dir = Path(spec["annotations"]) if spec.get("annotations") else None
    annotation_suffix = str(spec.get("annotation_suffix", ""))
    class_mode = str(spec["class_mode"]).lower()
    modality = str(spec["modality"]).lower()

    if binary_class_id_override is not None:
        binary_class_id = int(binary_class_id_override)
    else:
        binary_class_id = int(spec.get("binary_class_id", GENERIC_CRACK_CLASS_ID))

    invert_mask = bool(spec.get("invert_mask", False))

    for directory, description in ((images_dir, "images"), (boxes_dir, "boxes")):
        if not directory.exists():
            raise FileNotFoundError(f"{dataset_name}/{split}: missing {description} directory: {directory}")

    if annotation_type != "none" and (annotations_dir is None or not annotations_dir.exists()):
        raise FileNotFoundError(f"{dataset_name}/{split}: missing annotations directory: {annotations_dir}")

    if modality in {"both", "range"}:
        if range_dir is None or not range_dir.exists():
            raise FileNotFoundError(
                f"{dataset_name}/{split}: modality={modality} requires a valid range_images directory."
            )

    items = []

    for image_path in sorted(images_dir.iterdir()):
        if image_path.suffix.lower() not in IMAGE_EXTENSIONS:
            continue

        box_path = boxes_dir / f"{image_path.stem}.txt"

        if not box_path.exists():
            continue

        range_path = find_matching_image(range_dir, image_path.stem)

        if modality in {"both", "range"} and range_path is None:
            continue

        if annotation_type == "none":
            annotation_path = None

        elif annotation_type == "polygon":
            annotation_path = annotations_dir / f"{image_path.stem}{annotation_suffix}.txt"

            if not annotation_path.exists():
                continue

        else:
            annotation_path = find_matching_image(annotations_dir, image_path.stem, annotation_suffix)

            if annotation_path is None:
                continue

        items.append({
            "dataset_name": dataset_name,
            "source_name": str(spec.get("source_name", split)),
            "configured_split": split,
            "image_path": image_path,
            "image_root": images_dir,
            "range_path": range_path,
            "box_path": box_path,
            "annotation_path": annotation_path,
            "annotation_type": annotation_type,
            "class_mode": class_mode,
            "binary_class_id": binary_class_id,
            "prompt_class_id": (GENERIC_CRACK_CLASS_ID if class_mode == "binary" else None),
            "modality": modality,
            "invert_mask": invert_mask,
            "preprocess_mode": str(
                spec.get("preprocess_mode", ("dynamic_pad" if dataset_name.upper() == "ACP" else "resize"))
            ).lower(),
            "target_size": int(spec.get("target_size", 640)),
            "pad_multiple": int(spec.get("pad_multiple", 16)),
            "channel_mode": str(
                spec.get("channel_mode", ("grayscale_repeat" if dataset_name.upper() == "ACP" else "rgb"))
            ).lower(),
            "use_gt": split != "train",
        })

    if not items:
        raise RuntimeError(f"{dataset_name}/{split}: no complete samples were found.")

    return items


def discover_dataset_items(config_path, selected_datasets, split, default_gt_fraction, split_seed, split_dir):
    """Load predefined train/validation folders.

    Annotated training sources require gt_fraction=0 or 1. A predefined 10%
    guidance folder uses 1 to expose all its annotations. All complete samples
    in the configured folders are loaded. split_seed and split_dir are retained
    for compatibility with existing training calls.
    """
    requested_split = str(split).lower()
    if requested_split not in {"train", "val"}:
        raise ValueError("requested split must be train or val")

    specs = json.loads(Path(config_path).read_text(encoding="utf-8"))
    if not isinstance(specs, list):
        raise ValueError("Dataset configuration must be a JSON list.")

    for spec in specs:
        validate_spec(spec)

    selected_names = {str(name).lower() for name in selected_datasets}
    available_names = {str(spec["name"]).lower() for spec in specs}
    unknown = selected_names - available_names
    if unknown:
        raise ValueError(f"Unknown datasets: {sorted(unknown)}. Available: {sorted(available_names)}")

    binary_dataset_names = {"finds", "crack500", "cfd", "cracktree260", "crkwh100", "irt_crack", "deepcrack"}
    binary_only = bool(selected_names) and selected_names.issubset(binary_dataset_names)
    runtime_binary_class_id = 0 if binary_only else GENERIC_CRACK_CLASS_ID
    output = []
    contributed_names = set()

    for spec in specs:
        dataset_name = str(spec["name"])
        configured_split = str(spec["split"]).lower()
        if dataset_name.lower() not in selected_names or configured_split != requested_split:
            continue

        items = discover_source_items(
            spec,
            binary_class_id_override=(
                runtime_binary_class_id if str(spec["class_mode"]).lower() == "binary" else None
            ),
        )
        use_gt = requested_split == "val"
        if requested_split == "train" and str(spec["annotation_type"]).lower() != "none":
            fraction = float(spec.get("gt_fraction", default_gt_fraction))
            if fraction not in {0.0, 1.0}:
                raise ValueError(
                    f"{dataset_name}/{spec.get('source_name', configured_split)}: "
                    "predefined annotated training folders require gt_fraction=0 or 1. "
                    "Put the desired annotated subset in a separate folder and use gt_fraction=1."
                )
            use_gt = fraction == 1.0

        for item in items:
            item["use_gt"] = use_gt

        output.extend(items)
        contributed_names.add(dataset_name.lower())
        gt_count = sum(bool(item["use_gt"]) for item in items)
        print(
            f"{requested_split:>5} | {dataset_name:<15} | images={len(items)} | "
            f"GT={gt_count} | source={spec.get('source_name', configured_split)}"
        )

    missing = selected_names - contributed_names
    if missing:
        raise RuntimeError(f"Selected datasets contributed no {requested_split} data: {sorted(missing)}")
    if not output:
        raise RuntimeError(f"No samples found for split={requested_split}.")
    return output


def parse_box_records(item, width, height, parser):
    records = []

    for line in Path(item["box_path"]).read_text(encoding="utf-8", errors="ignore").splitlines():
        parts = line.split()

        if len(parts) < 5:
            continue

        if item["class_mode"] == "binary":
            line = " ".join([str(int(item["binary_class_id"]))] + parts[1:])

        parsed = parser(line, width, height)

        if parsed is None:
            continue

        class_id, box = parsed
        records.append({
            "class_id": int(class_id),
            "prompt_class_id": int(
                item.get("prompt_class_id", class_id) if item.get("prompt_class_id", None) is not None else class_id
            ),
            "box": box,
        })

    return records


def build_gt_instances(item, width, height, records, load_gray, read_polygon_instances, mask_to_boxmask):
    if not item.get("use_gt", False):
        return []

    annotation_type = item["annotation_type"]

    if annotation_type == "none":
        return []

    if annotation_type == "polygon":
        return read_polygon_instances(item["annotation_path"], width, height)

    mask = load_gray(item["annotation_path"])

    if mask is None:
        return []

    mask = mask > 0

    if item.get("invert_mask", False):
        mask = ~mask

    if mask.shape != (height, width):
        mask = cv2.resize(mask.astype(np.uint8), (width, height), interpolation=cv2.INTER_NEAREST).astype(bool)

    instances = []

    for record in records:
        box_mask = mask_to_boxmask(height, width, record["box"]).astype(bool)
        instances.append(
            {"class_id": int(record["class_id"]), "mask": mask & box_mask, "box": list(map(int, record["box"]))}
        )

    return instances
