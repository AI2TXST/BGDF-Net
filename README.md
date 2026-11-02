## Annotation-Efficient Box-Prompted Multimodal Learning for Multiclass Pavement Distress Instance Segmentation

This repository provides the implementation of the Box-Guided Dual-Modal Fusion Network (BGDF-Net), an annotation-efficient framework for pavement distress segmentation. It combines bounding-box supervision with limited dense-mask guidance and integrates multimodal intensity and range features through box-guided bidirectional gated fusion.

#### Note: This repository accompanies a manuscript currently under review.

The experiments use:

- **TxDOT ACP Dataset**: an instance-level multiclass pavement distress dataset.
- **Public Datasets**: public semantic binary pavement crack segmentation datasets: FIND, DeepCrack, IRT_Crack, Crack500.

## Repository Structure


| File | Description |
|---|---|
| `Training.py` | Training, validation, and checkpoint saving |
| `model.py` | BGDF-Net architecture |
| `datasets.py` | Dataset discovery and annotation loading |
| `dataset.json` | Dataset paths and supervision settings |
| `Test.py` | Inference and visualization |

## Training
Run the commands from the repository root. Update dataset paths in dataset.json to match your environment.

### Binary Pretraining

Train on FINDS, DeepCrack, and IRT-Crack:

```bash
CUDA_VISIBLE_DEVICES=0 python Training.py \
  --dataset_config dataset.json \
  --datasets FINDS deepcrack irt_crack \
  --output_dir runs/binary_train \
  --ablation no_sam3 no_clipping \
  --epochs 200 --batch_size 8 --num_workers 2 \
  --lr 2e-4 --precision bf16 --use_local_refinement \
  2>&1 | tee binary_train.log
```
For separate binary training, use one dataset name, such as `--datasets FINDS`, and a separate output directory.

### Multiclass ACP Fine-Tuning

```bash
CUDA_VISIBLE_DEVICES=0 python Training.py \
  --dataset_config dataset.json \
  --datasets ACP \
  --pretrained runs/binary_train/best_unified.pt \
  --output_dir runs/acp_finetune \
  --ablation no_sam3 no_clipping \
  --epochs 20 --batch_size 4 --num_workers 2 \
  --lr 2e-4 --precision bf16 --use_local_refinement \
  2>&1 | tee acp_finetune.log
```


## Testing

### Multiclass: ACP

```bash
CUDA_VISIBLE_DEVICES=0 python Test.py \
  --checkpoint runs/acp_finetune/best_unified.pt \
  --images ./ACP_paper/test/intensity \
  --range ./ACP_paper/test/range \
  --boxes ./ACP_paper/test/bbox \
  --polygon ./ACP_paper/test/polygon \
  --channel_mode rgb --class_mode multiclass \
  --modality both --preprocess_mode dynamic_pad --threshold 0.5 \
  --output_dir inference/acp_test \
  2>&1 | tee acp_test.log
```

### Binary: FINDS

```bash
CUDA_VISIBLE_DEVICES=0 python Test.py \
  --checkpoint runs/binary_train/best_unified.pt \
  --images ./FIND_Dataset/intensity/test/images \
  --range ./FIND_Dataset/range/test/images \
  --boxes ./FIND_Dataset/intensity/test/boxes \
  --masks ./FIND_Dataset/intensity/test/masks \
  --channel_mode rgb --class_mode binary --modality both \
  --preprocess_mode resize --target_size 256 --threshold 0.5 \
  --output_dir inference/finds_test \
  2>&1 | tee finds_test.log
```

Use the appropriate checkpoint and test paths, and match preprocessing to the training configuration. For intensity-only datasets, omit `--range` and use `--modality intensity`.

## Experimental Results


### Multiclass Pavement Distress Segmentation
The following multiclass results use dense-mask annotations for only 10% of the training images, with bounding-box supervision for all training images.

| Class | Instances | Dice ↑ | Precision ↑ | Recall ↑ | BF ↑ |
|---|---:|---:|---:|---:|---:|
| **All** | **6291** | **77.38** | **75.28** | **81.28** | **83.82** |
| Transverse | 1749 | 72.40 | 69.70 | 76.77 | 89.37 |
| Joint | 128 | 70.92 | 68.53 | 75.97 | 76.25 |
| Sealed transverse | 731 | 87.09 | 86.70 | 88.86 | 77.41 |
| Longitudinal | 1282 | 73.75 | 70.75 | 78.77 | 89.51 |
| Lane longitudinal | 521 | 73.18 | 69.36 | 79.45 | 88.47 |
| Sealed longitudinal | 1149 | 89.67 | 88.54 | 91.74 | 75.90 |
| Block | 67 | 71.23 | 75.04 | 70.68 | 80.96 |
| Alligator | 373 | 63.91 | 61.68 | 69.94 | 75.59 |
| Pothole | 291 | 79.29 | 78.88 | 81.74 | 79.09 |

### Binary Crack Segmentation

BGDF-Net results with different amounts of dense-mask guidance.

| Dataset | mask guidance | Annotated images | Precision ↑ | Recall ↑ | Dice ↑ |
|---|---:|---:|---:|---:|---:|
| FIND | 100% | 1,800 | 95.31 | 94.38 | 94.61 |
| FIND | 10% | 180 | 92.31 | 90.17 | 90.80 |
| FIND | 5% | 90 | 90.44 | 89.01 | 89.20 |
| IRT-Crack | 100% | 322 | 82.27 | 86.22 | 83.68 |
| IRT-Crack | 10% | 32 | 78.26 | 83.84 | 79.94 |
| IRT-Crack | 5% | 16 | 69.52 | 86.59 | 75.31 |
| DeepCrack | 100% | 255 | 85.21 | 81.64 | 82.22 |
| DeepCrack | 10% | 26 | 82.04 | 80.25 | 79.48 |
| DeepCrack | 5% | 13 | 78.26 | 81.48 | 76.20 |

## Citation
If you use this repository in your research, please cite our paper. Citation details will be added upon publication.
