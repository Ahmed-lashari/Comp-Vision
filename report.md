# Computer Vision — Assignments 1 & 2 Report

**Authors:** Ahmed Lashari (`Ahmed-lashari`), Rayan Hussain (`Rayan-Sunny`)  
**Instructor:** Dr. Hafeez Anwar (`hafeez.anwar@nu.edu.pk`)  
**Dataset:** `pizza_steak_sushi` (combined `train` + `test` = 300 images: `pizza`: 103, `steak`: 94, `sushi`: 103)  
**Repository:** [Ahmed-lashari/Comp-Vision](https://github.com/Ahmed-lashari/Comp-Vision)

---

## Dataset & Evaluation Protocol

For both assignments, the pre-existing `train` (225 images) and `test` (75 images) splits of `pizza_steak_sushi` are combined into a single dataset of **300 images** across 3 classes (`pizza`, `steak`, `sushi`). Both experiments are evaluated using **Repeated Stratified 5-Fold Cross-Validation** (`RepeatedStratifiedKFold(n_splits=5, n_repeats=10)` = 50 evaluation folds) with a **Linear SVM** classifier (`LinearSVC`), reporting the mean and standard deviation of **Classification Accuracy**, **Precision**, **Recall**, and **F1-score** across all folds.

---

## Assignment 1: Dense SIFT + Bag-of-Visual-Words + Linear SVM

### Methodology

1. Each image is resized to 256 × 256 pixels and converted to grayscale.
2. Dense SIFT descriptors are extracted on a regular grid across the image.
3. Descriptors are clustered using **Mini-Batch K-Means** for 5 visual vocabulary sizes: **10, 50, 100, 200, and 400** visual words. To prevent data leakage, the codebook in each CV fold is fitted only on that fold's training descriptors.
4. Each image is represented as an **L1-normalized histogram** of visual-word counts and classified with a **Linear SVM** (`LinearSVC`).

### Results

| Visual words | Accuracy mean | Accuracy std | Precision mean | Precision std | Recall mean | Recall std | F1 mean | F1 std |
| ------------ | ------------: | -----------: | -------------: | ------------: | ----------: | ---------: | ------: | -----: |
| 10           |        46.27% |        6.27% |         46.72% |         7.35% |      46.01% |      6.26% |  45.28% |  6.70% |
| 50           |        56.87% |        6.33% |         57.01% |         6.31% |      56.99% |      6.28% |  56.38% |  6.06% |
| 100          |        59.03% |        5.91% |         59.35% |         6.19% |      59.22% |      5.77% |  58.74% |  5.96% |
| 200          |        61.00% |        6.56% |         61.39% |         6.54% |      61.04% |      6.52% |  60.82% |  6.50% |
| **400**      |    **64.37%** |    **7.08%** |     **65.19%** |     **7.24%** |  **64.37%** |  **7.03%** | **64.33%** | **7.12%** |

- Increasing the visual vocabulary size consistently improved classification performance, with **400 visual words** achieving the highest mean accuracy (**64.37% ± 7.08%**) and F1-score (**64.33% ± 7.12%**).
- The mean confusion matrix and the 10 highest-confidence positive and negative images for each class are displayed in [`assign1.ipynb`](assign1.ipynb).

---

## Assignment 2: Pre-trained CNN Image Encodings + Linear SVM

### Methodology

1. **Pre-trained CNN Backbones (Hugging Face Hub):** Five pre-trained CNN models whose names contain `1k` or `21k` (ImageNet-1K / ImageNet-21K) are loaded via `timm` (`hf-hub:<model_id>`, `num_classes=0`) with their classification heads removed to extract global-pooled image embeddings:
   - `timm/resnet50.a1_in1k` (ResNet-50, ImageNet-1K, 2048-d)
   - `timm/densenet121.ra_in1k` (DenseNet-121, ImageNet-1K, 1024-d)
   - `timm/convnext_tiny.fb_in22k_ft_in1k` (ConvNeXt-Tiny, ImageNet-22K pre-trained & fine-tuned on ImageNet-1K, 768-d)
   - `timm/tf_efficientnetv2_s.in21k` (EfficientNetV2-S, ImageNet-21K, 1280-d)
   - `timm/mobilenetv3_large_100.miil_in21k` (MobileNetV3-Large, ImageNet-21K, 1280-d)
2. **Preprocessing & Classification:** Each image is preprocessed with the model's official inference transform. Extracted embeddings are **L2-normalized** (`Normalizer(norm='l2')`) and classified using a **Linear SVM** (`LinearSVC(C=1.0)`) within each fold of `RepeatedStratifiedKFold(n_splits=5, n_repeats=10, random_state=42)`.

### Results

| Model | Accuracy mean | Accuracy std | Precision mean | Precision std | Recall mean | Recall std | F1 mean | F1 std |
| ----- | ------------: | -----------: | -------------: | ------------: | ----------: | ---------: | ------: | -----: |
| **`timm/tf_efficientnetv2_s.in21k`** | **98.30%** | **1.58%** | **98.40%** | **1.52%** | **98.34%** | **1.54%** | **98.32%** | **1.57%** |
| `timm/convnext_tiny.fb_in22k_ft_in1k` | 97.23% | 1.81% | 97.34% | 1.78% | 97.24% | 1.79% | 97.22% | 1.83% |
| `timm/mobilenetv3_large_100.miil_in21k` | 96.57% | 2.04% | 96.81% | 1.74% | 96.62% | 2.03% | 96.57% | 2.04% |
| `timm/resnet50.a1_in1k` | 96.33% | 1.94% | 96.62% | 1.80% | 96.31% | 1.97% | 96.34% | 1.95% |
| `timm/densenet121.ra_in1k` | 93.97% | 2.33% | 94.41% | 2.18% | 93.97% | 2.32% | 93.98% | 2.31% |

### Mean Confusion Matrix (`timm/tf_efficientnetv2_s.in21k`)

Averaged across the 10 repeats of 5-fold cross-validation (300 images per repeat):

| True \ Predicted | `pizza` | `steak` | `sushi` |
| --- | ---: | ---: | ---: |
| **`pizza`** (103) | **99.0** | 1.0 | 3.0 |
| **`steak`** (94) | 0.0 | **93.9** | 0.1 |
| **`sushi`** (103) | 1.0 | 0.0 | **102.0** |

The plotted confusion matrix and the 10 highest-confidence positive and negative image grids for each class (`pizza`, `steak`, `sushi`) ranked by out-of-fold `LinearSVC.decision_function` scores are displayed in [`assign2.ipynb`](assign2.ipynb).

---

## Comparison & Conclusion

- **Dense SIFT BoW + Linear SVM (Assignment 1)** reached a best mean accuracy of **64.37% ± 7.08%** (400 visual words), as local gradient histograms struggle with high intra-class variation in food appearance, lighting, and plating.
- **Pre-trained CNN Encodings + Linear SVM (Assignment 2)** improved mean accuracy by **+33.93 percentage points** to **98.30% ± 1.58%** (`timm/tf_efficientnetv2_s.in21k`), with all 5 CNN models exceeding **93.9%** accuracy.
- Models pre-trained on **ImageNet-21K / 22K** (`tf_efficientnetv2_s.in21k`, `convnext_tiny.fb_in22k_ft_in1k`, `mobilenetv3_large_100.miil_in21k`) ranked as the top 3 models, showing stronger transferable representations than ImageNet-1K-only backbones (`resnet50.a1_in1k`, `densenet121.ra_in1k`).
