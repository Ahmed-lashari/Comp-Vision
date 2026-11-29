# Assignment 1

## Method

The training and test folders are combined into one dataset. Images are resized to 256 x 256 pixels and Dense SIFT descriptors are extracted on a regular grid.

The descriptors are clustered with Mini-Batch K-Means using 10, 50, 100, 200, and 400 visual words. Each image is represented by an L1-normalized histogram and classified with a linear SVM.

The vocabulary sizes are evaluated with RepeatedStratifiedKFold using 5 folds and 10 repeats. The codebook for each fold is fitted only from that fold's training images.

## Results

| Visual words | Accuracy mean | Accuracy std | Precision mean | Precision std | Recall mean | Recall std | F1 mean | F1 std |
| ------------ | ------------: | -----------: | -------------: | ------------: | ----------: | ---------: | ------: | -----: |
| 10           |        46.27% |        6.27% |         46.72% |         7.35% |      46.01% |      6.26% |  45.28% |  6.70% |
| 50           |        56.87% |        6.33% |         57.01% |         6.31% |      56.99% |      6.28% |  56.38% |  6.06% |
| 100          |        59.03% |        5.91% |         59.35% |         6.19% |      59.22% |      5.77% |  58.74% |  5.96% |
| 200          |        61.00% |        6.56% |         61.39% |         6.54% |      61.04% |      6.52% |  60.82% |  6.50% |
| 400          |        64.37% |        7.08% |         65.19% |         7.24% |      64.37% |      7.03% |  64.33% |  7.12% |

The 400-word vocabulary gave the highest mean accuracy and F1-score.

The notebook also displays the mean confusion matrix and the 10 highest-confidence positive and negative images for each class.

## Usage

Install the required packages:

```bash
python3 -m pip install opencv-python numpy matplotlib scikit-learn
```
