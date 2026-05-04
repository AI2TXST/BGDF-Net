## Pavement Crack Segmentation Using TxDOT and FIND Datasets

This repository provides code for pavement crack segmentation using weakly supervised and foundation-model-based segmentation pipelines.

The experiments use:

- **TxDOT Range Images**: an instance-level pavement distress dataset.
- **FIND Dataset**: a public semantic binary pavement crack segmentation dataset.

## Repository Structure

The repository includes the following modules:

1. **SAM2 Inference**
   - Zero-shot crack segmentation using SAM2.

2. **SAM3 Inference**
   - Zero-short with text prompt based crack segmentation without task-specific training.

3. **SAM3 Box-Only Training**
   - Weakly supervised training using bounding-box annotations only.

4. **SAM3 Box-Only Training with Ranker**
   - Box-supervised training with a mask-ranking module for pseudo-mask selection.

5. **SAM3 EMA Student–Teacher Training**
   - EMA-based student–teacher training with ranker and box-based weak supervision losses.

## Experimental Results

| Dataset | Method | Dice | IoU |
|---|---:|---:|---:|
| TxDOT | SAM2 | 0.4579 | 0.3384 |
| TxDOT | SAM3 | 0.6270 | 0.4991 |
| TxDOT | SAM3 Box-Only | 0.7085 | 0.5921 |
| TxDOT | SAM3 Box-Only + Ranker | 0.7123 | 0.5958 |
| FIND | SAM3 EMA + Box + Ranker + Fusion | 0.8074 | 0.6864 |

## Summary

The results show that SAM3 provides stronger segmentation performance than SAM2 on the TxDOT dataset. Box-only weak supervision further improves the performance, and adding a ranker provides a small additional gain. On the public FIND dataset, the EMA student–teacher framework with box supervision, ranker, and fusion showed the performance gain of proposed approach.
