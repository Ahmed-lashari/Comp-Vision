# Assignment 2

## Method

The training and test folders are combined into one dataset. Pooled image encodings are extracted from 5 pre-trained CNN models on Hugging Face containing `1k` or `21k` in their name: `timm/resnet50.a1_in1k`, `timm/densenet121.ra_in1k`, `timm/convnext_tiny.fb_in22k_ft_in1k`, `timm/tf_efficientnetv2_s.in21k`, and `timm/mobilenetv3_large_100.miil_in21k`.

Each image representation is L2-normalized and classified with a linear SVM (`LinearSVC`). All 5 models are evaluated with `RepeatedStratifiedKFold` using 5 folds and 10 repeats.

## Results

| Model | Accuracy mean | Accuracy std | Precision mean | Precision std | Recall mean | Recall std | F1 mean | F1 std |
| ----- | ------------: | -----------: | -------------: | ------------: | ----------: | ---------: | ------: | -----: |
| `timm/tf_efficientnetv2_s.in21k` | 98.30% | 1.58% | 98.40% | 1.52% | 98.34% | 1.54% | 98.32% | 1.57% |
| `timm/convnext_tiny.fb_in22k_ft_in1k` | 97.23% | 1.81% | 97.34% | 1.78% | 97.24% | 1.79% | 97.22% | 1.83% |
| `timm/mobilenetv3_large_100.miil_in21k` | 96.57% | 2.04% | 96.81% | 1.74% | 96.62% | 2.03% | 96.57% | 2.04% |
| `timm/resnet50.a1_in1k` | 96.33% | 1.94% | 96.62% | 1.80% | 96.31% | 1.97% | 96.34% | 1.95% |
| `timm/densenet121.ra_in1k` | 93.97% | 2.33% | 94.41% | 2.18% | 93.97% | 2.32% | 93.98% | 2.31% |

`timm/tf_efficientnetv2_s.in21k` gave the highest mean accuracy and F1-score.

The notebook also displays the mean confusion matrix and the 10 highest-confidence positive and negative images for each class.

## Usage

Install the required packages:

```bash
python3 -m pip install torch torchvision timm huggingface_hub numpy matplotlib pillow scikit-learn
```
