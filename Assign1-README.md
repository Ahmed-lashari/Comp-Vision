## Method

Images are classified using Dense SIFT descriptors and a Bag-of-Visual-Words representation.

1. Resize training and test images to 256 x 256 pixels.
2. Extract SIFT descriptors from keypoints placed on a regular grid with a spacing of 16 pixels.
3. Cluster training descriptors with Mini-Batch K-Means for vocabularies of 10, 50, 100, 200, and 400 visual words.
4. Represent each image by an L1-normalized histogram of visual-word counts.
5. Classify the histograms using a linear SVM.

The visual vocabulary is learned using only training data. A three-fold stratified cross-validation selects the vocabulary size. The final model is then evaluated on the provided test set.

## Results

| Visual words | Mean cross-validation accuracy |
| ------------ | -----------------------------: |
| 10           |                         46.67% |
| 50           |                         60.00% |
| 100          |                         58.22% |
| 200          |                         62.67% |
| 400          |                         60.89% |

The 200-word vocabulary gave the highest cross-validation accuracy.

Final held-out test accuracy: 56.00%

## Usage

Install the required packages:

```bash
python3 -m pip install opencv-python numpy matplotlib scikit-learn
```

Start Jupyter:

```bash
jupyter notebook
```

Open `assign1.ipynb` and run all cells in order.
