<p align="center">
  <img src="assets/banner.png" alt="Garbage Image Classification: Deep Learning versus Classical Machine Learning" width="100%">
</p>

# Garbage Image Classification: Deep Learning versus Classical Machine Learning

Course project for **DS3122: Data Modeling**, College of Computing, Umm Al-Qura University.

This project classifies waste images into 10 material categories and compares two deep learning models with a classical machine learning baseline, all trained and tested on exactly the same data split.

## Results

Test set: 1,839 images (same split for every model).

| Model | Accuracy | Macro precision | Macro recall | Macro F1 |
|---|---|---|---|---|
| **MobileNetV2 (fine-tuned)** | **0.8434** | **0.8266** | **0.8411** | **0.8308** |
| Custom CNN | 0.6417 | 0.6294 | 0.6412 | 0.6256 |
| HOG + Linear SVM | 0.5285 | 0.4876 | 0.5022 | 0.4877 |

Macro F1 is the main metric because the classes are imbalanced (4.18 : 1). The neural network results can vary slightly between runs, even with a fixed seed.

## Dataset

- **Garbage Classification V2**, `standardized_256` version, by S. Kunwar: [Kaggle page](https://www.kaggle.com/datasets/sumn2u/garbage-classification-v2).
- 12,259 RGB images, 256×256 pixels, 10 classes: battery, biological, cardboard, clothes, glass, metal, paper, plastic, shoes, trash.
- The dataset is **not included** in this repository. The notebook downloads it with `kagglehub`. Please check the license on the dataset page.

## What the project does

1. **Exploration and data quality:** class distribution, sample images, corrupted file check, exact duplicates (MD5) and near-duplicates (dHash).
2. **Preprocessing:** resize (128×128 for deep learning, 64×64 grayscale for the SVM), model-specific normalization, training-only augmentation (flip, rotation, zoom), stratified 70/15/15 split (seed 42) and balanced class weights.
3. **Models:**
   - Custom CNN trained from scratch (3 convolution blocks).
   - MobileNetV2 with ImageNet transfer learning and fine-tuning of the last 30 layers.
   - HOG features + Linear SVM (regularization `C` tuned on the validation set).
4. **Evaluation:** accuracy, macro precision, recall and F1, per-class results and confusion matrices.

## Repository structure

```
garbage-image-classification/
├── README.md
├── requirements.txt
├── .gitignore
├── assets/
│   └── banner.png
├── notebooks/
│   └── DM_Project.ipynb        # full pipeline, with outputs
├── splits/
│   ├── train_split.csv
│   ├── val_split.csv
│   └── test_split.csv
└── figures/                    # plots used in the report
```

## How to run

1. Open `notebooks/DM_Project.ipynb` in **Kaggle** or **Google Colab** with a GPU.
2. Install the requirements if needed: `pip install -r requirements.txt`.
3. Run all cells from top to bottom (the first cells download the dataset with `kagglehub`).
4. Do not change the seed (`SEED = 42`) if you want the same split as the reported results.

## Team

- Bayan Bandar Almatrafi
- Fay Salman Alzahrany
- Khulood Siraj Alkhuzaee
- Saja Seraj Alamoudi

Supervised by Dr. Tahani Alqurashi.

## References

- S. Kunwar, "The Garbage Dataset (GD): A multi-class image benchmark for automated waste segregation," arXiv:2602.10500, 2026.
- M. Sandler et al., "MobileNetV2: Inverted residuals and linear bottlenecks," CVPR, 2018.
- N. Dalal and B. Triggs, "Histograms of oriented gradients for human detection," CVPR, 2005.
