# BGDF-Net: Annotation-Efficient Box-Guided Multimodal Fusion for Multiclass Pavement Distress Instance Segmentation

This repository provides the supplementary source code for the Box-Guided Dual-Modal Fusion Network (BGDF-Net), an annotation-efficient framework for multiclass pavement distress instance segmentation. BGDF-Net combines bounding-box supervision with limited dense-mask guidance and integrates features from paired intensity and range images through box-guided bidirectional gated fusion.

## Environment

The experiments used Python 3.11.17 and PyTorch 2.8.0+cu128 (CUDA 12.8) on an NVIDIA RTX A6000 GPU.

## Requirements

- Python 3.11 (recommended)
- PyTorch with CUDA support for GPU training
- Additional Python dependencies listed in `requirements.txt`

## Datasets

| Dataset | Role |
| --- | --- |
| ACP | Nine-class pavement distress instance segmentation using paired intensity and range images. |
| ACP-700 | Held-out subset of 700 paired ACP samples evaluated in four categories (Crack, Sealed Crack, Joint, and Material Loss). |
| FIND, DeepCrack, IRT-Crack, and Crack500 | Public benchmarks for binary crack segmentation. |

This supplementary archive contains the source code and configuration files. The commands below require local copies of the datasets. Download the public binary crack segmentation benchmarks from their original sources and prepare them according to the protocols described in the paper. We plan to publicly release the full ACP-700 subset and the model weights upon publication.

## Repository Structure

| File | Description |
| --- | --- |
| `Training.py` | Training, validation, and checkpoint saving |
| `model.py` | BGDF-Net architecture |
| `datasets.py` | Dataset discovery and annotation loading |
| `dataset.json` | Dataset paths and supervision settings for training |
| `Test.py` | Box-prompted inference, evaluation, and visualization |

## Training

Update the paths in `dataset.json` to match your local data. The values passed to `--datasets` match the dataset keys in that file.

### Binary Pretraining

```bash
CUDA_VISIBLE_DEVICES=0 python Training.py \
  --dataset_config dataset.json \
  --datasets FINDS deep_crack irt_crack \
  --output_dir runs/binary_train \
  --epochs 200 --batch_size 8 --num_workers 2 \
  --lr 2e-4 --precision bf16 --use_local_refinement \
  2>&1 | tee binary_train.log
```

For FIND-only training, use `--datasets FINDS --output_dir runs/finds_train`.

### Multiclass ACP Fine-Tuning

```bash
CUDA_VISIBLE_DEVICES=0 python Training.py \
  --dataset_config dataset.json \
  --datasets ACP \
  --pretrained runs/binary_train/best_unified.pt \
  --output_dir runs/acp_finetune \
  --epochs 20 --batch_size 4 --num_workers 2 \
  --lr 2e-4 --precision bf16 --use_local_refinement \
  2>&1 | tee acp_finetune.log
```

`--pretrained` initializes a new training run from model weights. To continue an interrupted run, use `--resume` with its `last_unified.pt` checkpoint.

## Evaluation

Run the commands from the repository root. Adjust the dataset and checkpoint paths to match your local files. `Test.py` reads the input paths from the command line.

### ACP-700 (Four Categories)

The four categories are Crack, Joint, Sealed Crack, and Material Loss.

Use the nine-class ACP checkpoint associated with the ACP-700 experiment. The evaluator maps the learned class prompts to the four ACP-700 categories. Keep the paired intensity and range images, bounding-box text files, and ground-truth region NPZ files in their respective directories.

```bash
CUDA_VISIBLE_DEVICES=0 python Test.py \
  --checkpoint runs/acp_full_ablation/best_unified.pt \
  --images ./ACP_700/intensity \
  --range ./ACP_700/range \
  --boxes ./ACP_700/boxes \
  --regions ./ACP_700/regions \
  --dataset_mode acp_public --box_id_base 0 \
  --channel_mode rgb --class_mode multiclass --modality both \
  --preprocess_mode dynamic_pad --threshold 0.5 \
  --output_dir inference/acp_700_test \
  2>&1 | tee acp_700_test.log
```

### ACP (Nine Classes)

```bash
CUDA_VISIBLE_DEVICES=0 python Test.py \
  --checkpoint runs/acp_finetune/best_unified.pt \
  --images ./ACP_Dataset/test/intensity \
  --range ./ACP_Dataset/test/range \
  --boxes ./ACP_Dataset/test/bbox \
  --polygons ./ACP_Dataset/test/polygon \
  --channel_mode rgb --class_mode multiclass --modality both \
  --preprocess_mode dynamic_pad --threshold 0.5 \
  --output_dir inference/acp_test \
  2>&1 | tee acp_test.log
```

### FIND (Binary Crack Segmentation)

Use the checkpoint associated with the FIND experiment.

```bash
CUDA_VISIBLE_DEVICES=0 python Test.py \
  --checkpoint runs/find_10guide/best_unified.pt \
  --images ./FIND_Dataset/intensity/test/images \
  --range ./FIND_Dataset/range/test/images \
  --boxes ./FIND_Dataset/intensity/test/boxes \
  --masks ./FIND_Dataset/intensity/test/masks \
  --class_mode binary \
  --modality both \
  --preprocess_mode resize \
  --target_size 256 \
  --channel_mode rgb \
  --threshold 0.5 \
  --output_dir ./inference/finds_test10guide \
  2>&1 | tee ./finds_test10guide.log
```

For intensity-only datasets, use `--modality intensity` and omit `--range`. Use the preprocessing settings associated with the checkpoint.

### DeepCrack (Single-Modality Binary Crack Segmentation)

```bash
CUDA_VISIBLE_DEVICES=0 python Test.py \
  --checkpoint ./runs/deepcrack_10/best_unified.pt \
  --images ./deepcrack/test_img \
  --boxes ./deepcrack/test_gtbox \
  --masks ./deepcrack/test_lab \
  --class_mode binary \
  --preprocess_mode resize \
  --target_size 256 \
  --channel_mode rgb \
  --threshold 0.5 \
  --output_dir ./inference/deepcrack_10test \
  2>&1 | tee ./deepcrack_10test.log
```

See the manuscript and supplementary PDF for the nine-class ACP, binary benchmark, and cross-pavement results.

## Custom Datasets

The training and evaluation scripts support custom binary and multiclass datasets prepared in the annotation formats expected by the scripts. Use the existing configurations as examples.

### Training on a Custom Dataset

1. Add a dataset entry to `dataset.json`. Set the training and validation paths for images, bounding boxes, and any available masks or polygons. Include the paths to paired range images when using both modalities. Set the dataset mode and dense-mask guidance fraction for your experiment.
2. For a new multiclass taxonomy, follow the class configuration instructions at the top of `model.py`. Update the class names, prompts, and thin/broad class groups so they match the annotation IDs.
3. Adapt a training command above. Pass the new dataset key to `--datasets`, the configuration path to `--dataset_config`, and a new run directory to `--output_dir`.

### Evaluating a Custom Dataset

1. Adapt an evaluation command above. Pass the appropriate checkpoint and test paths to `Test.py` using `--checkpoint`, `--images`, and `--boxes`. Add `--range` for paired inputs or use `--modality intensity` for intensity-only input. Match the preprocessing settings to the checkpoint.
2. For metric evaluation, pass the reference masks via `--masks` or the YOLO polygon annotations via `--polygons`. Use `--no_gt` for prediction only.
3. For a multiclass checkpoint, use direct routing when the test annotation IDs match the checkpoint's class IDs. To evaluate a different label set with an existing multiclass checkpoint, follow the custom dataset instructions in `Test.py`. Set `CUSTOM_CLASS_NAMES` and `CUSTOM_CLASS_ROUTES`, then pass `--routing_mode grouped`.

## License

All rights reserved. This source code is provided solely for confidential peer
review of the accompanying manuscript. Reviewers may inspect and run the code
solely to evaluate the submission. Any other use, public posting, or
redistribution requires prior written permission from the copyright holders.
