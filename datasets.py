"""Dataset discovery and annotation-loading utilities."""

import hashlib
import json
from pathlib import Path

import cv2
import numpy as np

from model import GENERIC_CRACK_CLASS_ID

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}


def deterministic_fraction_indices(length, fraction, seed, namespace):
    """Select an exact, reproducible fraction of item indices."""
    length = int(length)
    fraction = float(fraction)
    if not 0.0 <= fraction <= 1.0:
        raise ValueError("gt_fraction must be in [0, 1]")
    if length <= 0 or fraction <= 0.0:
        return set()
    count = min(length, max(1, int(np.floor(length * fraction + 0.5))))
    if count == length:
        return set(range(length))
    digest = hashlib.sha256(f"{int(seed)}|{namespace}".encode("utf-8")).digest()
    local_seed = int.from_bytes(digest[:8], byteorder="little", signed=False)
    generator = np.random.default_rng(local_seed)
    return {int(index) for index in generator.choice(length, size=count, replace=False)}


def load_dataset_config(config_path):
    """Load dataset configuration entries."""
    payload = json.loads(Path(config_path).read_text(encoding="utf-8"))
    if not isinstance(payload, list):
        raise ValueError("Dataset configuration must be a JSON list.")
    return payload



def resolve_selected_dataset_modes(config_path, selected_datasets):
    """Determine each selected dataset's class mode from JSON.

    A dataset may have multiple entries (e.g. train, val, annotated and
    box-only sources), but every entry bearing the same name must agree on
    class_mode. Dataset name comparisons are case-insensitive.
    """
    selected_names = {str(name).strip().lower() for name in selected_datasets}
    if not selected_names:
        raise ValueError("At least one dataset must be selected")

    modes = {}
    available_names = set()
    for spec in load_dataset_config(config_path):
        validate_spec(spec)
        dataset_name = str(spec["name"]).strip().lower()
        available_names.add(dataset_name)
        if dataset_name not in selected_names:
            continue
        mode = str(spec["class_mode"]).lower()
        if dataset_name in modes and modes[dataset_name] != mode:
            raise ValueError(
                f"{spec['name']}: conflicting class_mode definitions across JSON entries: "
                f"{modes[dataset_name]!r} and {mode!r}. "
                "All entries for one dataset must agree."
            )
        modes[dataset_name] = mode

    unknown = selected_names - available_names
    if unknown:
        raise ValueError(
            f"Unknown datasets: {sorted(unknown)}. Available: {sorted(available_names)}"
        )
    return modes


def _normalize_class_group(values, class_names, field_name):
    if values is None:
        return None
    if not isinstance(values, (list, tuple)):
        raise ValueError(f"{field_name} must be a list of class IDs or class names")
    name_to_id = {name: index for index, name in enumerate(class_names)}
    output = set()
    for value in values:
        if isinstance(value, str) and value in name_to_id:
            output.add(name_to_id[value])
        else:
            try:
                output.add(int(value))
            except (TypeError, ValueError) as error:
                raise ValueError(f"Invalid {field_name} entry: {value!r}") from error
    invalid = output - set(range(len(class_names)))
    if invalid:
        raise ValueError(f"{field_name} contains invalid class IDs: {sorted(invalid)}")
    return output


def resolve_multiclass_classes(config_path, selected_datasets, class_definition=None):
    """Resolve multiclass metadata from the model definitions."""
    specs = load_dataset_config(config_path)
    for spec in specs:
        validate_spec(spec)

    selected_names = {str(name).lower() for name in selected_datasets}
    selected_specs = [spec for spec in specs if str(spec["name"]).lower() in selected_names]
    available_names = {str(spec["name"]).lower() for spec in specs}
    unknown = selected_names - available_names
    if unknown:
        raise ValueError(f"Unknown datasets: {sorted(unknown)}. Available: {sorted(available_names)}")
    if not selected_specs:
        raise ValueError("At least one configured dataset must be selected")

    classes = dict(class_definition or {})

    class_names_value = classes.get("class_names")
    if not isinstance(class_names_value, list) or not class_names_value:
        raise ValueError(
            "Multiclass training requires CLASS_NAMES and shape groups from model.py."
        )
    class_names = [str(name).strip() for name in class_names_value]
    if any(not name for name in class_names) or len(set(class_names)) != len(class_names):
        raise ValueError("class_names must contain unique, non-empty names")

    prompt_value = classes.get("class_prompts")
    if prompt_value is None:
        prompts = {name: name.replace("_", " ") for name in class_names}
    elif isinstance(prompt_value, dict):
        prompts = {name: str(prompt_value.get(name, name.replace("_", " "))).strip() for name in class_names}
    elif isinstance(prompt_value, list) and len(prompt_value) == len(class_names):
        prompts = {name: str(value).strip() for name, value in zip(class_names, prompt_value)}
    else:
        raise ValueError("class_prompts must be a name-to-prompt object or a list aligned with class_names")

    thin_value = classes.get("thin_classes")
    broad_value = classes.get("broad_classes")
    thin = _normalize_class_group(thin_value, class_names, "thin_classes") or set()
    broad = _normalize_class_group(broad_value, class_names, "broad_classes") or set()
    overlap = thin & broad
    if overlap:
        raise ValueError(f"Classes cannot be both thin and broad: {sorted(overlap)}")
    unassigned = set(range(len(class_names))) - thin - broad
    if unassigned:
        missing_names = [class_names[class_id] for class_id in sorted(unassigned)]
        raise ValueError(
            "Every multiclass category must be assigned to thin_classes or "
            f"broad_classes; unassigned: {missing_names}"
        )

    return {
        "class_names": class_names,
        "class_prompts": prompts,
        "thin_classes": thin,
        "broad_classes": broad,
        "num_classes": len(class_names),
        "use_class_conditioning": bool(classes.get("use_class_conditioning", True)),
    }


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

    acp_native_default = str(spec["name"]).upper() == "ACP"
    preprocess_mode = str(
        spec.get("preprocess_mode", "dynamic_pad" if acp_native_default else "resize")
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

    if "class_names" in spec:
        names = spec["class_names"]
        if not isinstance(names, list) or not names or any(not str(name).strip() for name in names):
            raise ValueError(f"{spec['name']}: class_names must be a non-empty list")

    if "class_id_map" in spec:
        mapping = spec["class_id_map"]
        if not isinstance(mapping, dict):
            raise ValueError(f"{spec['name']}: class_id_map must be an object")
        try:
            normalized = {int(source): int(target) for source, target in mapping.items()}
        except (TypeError, ValueError) as error:
            raise ValueError(f"{spec['name']}: class_id_map keys and values must be integers") from error
        if any(source < 0 or target < 0 for source, target in normalized.items()):
            raise ValueError(f"{spec['name']}: class_id_map IDs must be non-negative")


def discover_source_items(spec, binary_class_id_override=None, runtime_num_classes=None):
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
    class_id_map = {int(source): int(target) for source, target in spec.get("class_id_map", {}).items()}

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
            "class_id_map": class_id_map,
            "num_classes": (None if runtime_num_classes is None else int(runtime_num_classes)),
            "modality": modality,
            "invert_mask": invert_mask,
            "preprocess_mode": str(
                spec.get("preprocess_mode", "dynamic_pad" if dataset_name.upper() == "ACP" else "resize")
            ).lower(),
            "target_size": int(spec.get("target_size", 640)),
            "pad_multiple": int(spec.get("pad_multiple", 16)),
            "channel_mode": str(
                spec.get("channel_mode", "grayscale_repeat" if dataset_name.upper() == "ACP" else "rgb")
            ).lower(),
            "use_gt": split != "train",
        })

    if not items:
        raise RuntimeError(f"{dataset_name}/{split}: no complete samples were found.")

    return items


def discover_dataset_items(
    config_path,
    selected_datasets,
    split,
    default_gt_fraction,
    split_seed,
    runtime_classes=None,
):
    """Discover configured samples for one split."""
    requested_split = str(split).lower()
    if requested_split not in {"train", "val"}:
        raise ValueError("requested split must be train or val")

    # The JSON determines the training regime.
    selected_modes = resolve_selected_dataset_modes(config_path, selected_datasets)
    selected_names = set(selected_modes)
    binary_only = all(mode == "binary" for mode in selected_modes.values())
    runtime_binary_class_id = 0 if binary_only else GENERIC_CRACK_CLASS_ID
    specs = load_dataset_config(config_path)
    runtime_num_classes = None if runtime_classes is None else int(runtime_classes["num_classes"])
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
            runtime_num_classes=runtime_num_classes,
        )
        if requested_split == "val":
            gt_indices = set(range(len(items)))
        elif str(spec["annotation_type"]).lower() == "none":
            gt_indices = set()
        else:
            class_mode = str(spec["class_mode"]).lower()
            fraction = float(spec.get("gt_fraction", default_gt_fraction))
            if class_mode == "binary":
                namespace = "|".join(
                    [
                        dataset_name,
                        str(spec.get("source_name", configured_split)),
                        str(spec.get("images", "")),
                    ]
                )
                gt_indices = deterministic_fraction_indices(
                    len(items), fraction, split_seed, namespace
                )
            elif fraction in {0.0, 1.0}:
                gt_indices = set(range(len(items))) if fraction == 1.0 else set()
            else:
                raise ValueError(
                    f"{dataset_name}/{spec.get('source_name', configured_split)}: "
                    "multiclass annotated training sources require gt_fraction=0 or 1."
                )

        for item_index, item in enumerate(items):
            item["use_gt"] = item_index in gt_indices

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
    class_id_map = {int(source): int(target) for source, target in item.get("class_id_map", {}).items()}
    num_classes = item.get("num_classes")

    for line in Path(item["box_path"]).read_text(encoding="utf-8", errors="ignore").splitlines():
        parts = line.split()

        if len(parts) < 5:
            continue

        try:
            source_class_id = int(float(parts[0]))
        except ValueError:
            continue

        if item["class_mode"] == "binary":
            class_id = int(item["binary_class_id"])
        else:
            class_id = int(class_id_map.get(source_class_id, source_class_id))
        if num_classes is not None and not 0 <= class_id < int(num_classes):
            raise ValueError(
                f"{item['dataset_name']}: mapped box class ID {class_id} is outside "
                f"[0, {int(num_classes) - 1}] in {item['box_path']}"
            )
        line = " ".join([str(class_id)] + parts[1:])

        parsed = parser(line, width, height)

        if parsed is None:
            continue

        class_id, box = parsed
        records.append({
            "class_id": int(class_id),
            "source_class_id": int(source_class_id),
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
        raw_instances = read_polygon_instances(item["annotation_path"], width, height)
        if item["class_mode"] == "binary":
            return raw_instances
        class_id_map = {int(source): int(target) for source, target in item.get("class_id_map", {}).items()}
        num_classes = item.get("num_classes")
        instances = []
        for instance in raw_instances:
            source_class_id = int(instance["class_id"])
            class_id = int(class_id_map.get(source_class_id, source_class_id))
            if num_classes is not None and not 0 <= class_id < int(num_classes):
                raise ValueError(
                    f"{item['dataset_name']}: mapped polygon class ID {class_id} is outside "
                    f"[0, {int(num_classes) - 1}] in {item['annotation_path']}"
                )
            mapped = dict(instance)
            mapped["source_class_id"] = source_class_id
            mapped["class_id"] = class_id
            instances.append(mapped)
        return instances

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
