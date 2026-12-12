# Weather Image Classification with CNNs

Classifying weather conditions from images into five classes: **cloudy, foggy, rainy, shine and sunrise**. The project compares four CNN architectures, one trained from scratch and three fine-tuned from ImageNet-pretrained weights (transfer learning).

![Python](https://img.shields.io/badge/Python-3776AB?logo=python&logoColor=white)
![TensorFlow](https://img.shields.io/badge/TensorFlow-FF6F00?logo=tensorflow&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?logo=pytorch&logoColor=white)

## Pipeline

1. **Exploration:** class distribution, sample images and image-size analysis.
2. **Preprocessing:** image quality checks, train/validation/test split, class weights for imbalance, data augmentation.
3. **Training:** four architectures. The transfer-learning models were trained in two phases: frozen base first, then fine-tuning.
4. **Evaluation:** accuracy, precision, recall, F1, confusion matrices and ROC/AUC on a held-out test set of 150 images.

## Results

| Model | Training | Framework | Test accuracy | F1 |
|---|---|---|---|---|
| **Inception v1 (GoogLeNet)** | Transfer learning | PyTorch | **90.7%** | **0.907** |
| MobileNetV2 | Transfer learning + fine-tuning | TensorFlow/Keras | 89.3% | 0.892 |
| ResNet50 | Transfer learning + fine-tuning | TensorFlow/Keras | 86.7% | 0.867 |
| VGG-19 | From scratch | TensorFlow/Keras | 85.3% | 0.851 |

Inception v1 reached a mean AUC of 0.99 across the five classes. MobileNetV2 came close at a much smaller model size.

## Repository contents

| Notebook | Description |
|---|---|
| `Exploring.ipynb` | Dataset exploration and visualization |
| `pre_processing.ipynb` | Quality checks, splitting, class weights and augmentation |
| `VGG_19.ipynb` | VGG-19 trained from scratch |
| `RESNET.ipynb` | ResNet50 with transfer learning |
| `MOBILENET.ipynb` | MobileNetV2 with transfer learning |
| `INCEPTION_V1.ipynb` | Inception v1 with transfer learning (PyTorch) |

A full project report is included as a Word document.

## How to run

The notebooks were written for Google Colab with a GPU runtime. Run `Exploring.ipynb` and `pre_processing.ipynb` first, then any of the model notebooks.

## Tech stack

Python · TensorFlow/Keras · PyTorch · torchvision · scikit-learn · OpenCV · Pandas · Matplotlib / Seaborn
