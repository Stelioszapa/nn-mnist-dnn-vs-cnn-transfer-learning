# DNN vs CNN on MNIST & Transfer Learning to Fashion-MNIST

Coursework for **Neural Networks & Computer Vision** (Assignment 1), Department of Applied Informatics, University of Macedonia.

- **Question 1:** compare a fully connected DNN with a CNN on MNIST using 6-fold stratified cross-validation.
- **Question 2:** test whether weights pre-trained on MNIST help on Fashion-MNIST, compared with training from scratch.

## Architectures

| Model | Layers | Params |
|---|---|---|
| DNN | Flatten → Dense 512 → Dropout 0.3 → Dense 256 → Dropout 0.3 → Dense 128 → Dense 10 (softmax) | ~567k |
| CNN | Conv 32 (3×3) → MaxPool → Conv 64 (3×3) → MaxPool → Flatten → Dense 128 → Dropout 0.4 → Dense 10 (softmax) | ~120k |

Training setup: Adam, sparse categorical cross-entropy, batch size 128, ReLU in all hidden layers.

## Results (test set, mean over 6 folds)

**Question 1: MNIST**

| Model | Accuracy | Macro F1 |
|---|---|---|
| DNN | 98.02% | 0.9801 |
| **CNN** | **99.17%** | **0.9916** |

**Question 2: Fashion-MNIST**

| Model | Accuracy |
|---|---|
| **CNN from scratch** (150 epochs) | **91.84% ± 0.27** |
| CNN transfer (freeze 40 ep. + fine-tune 20 ep., lr 1e-4) | 90.34% ± 0.13 |
| DNN from scratch | 89.58% ± 0.20 |
| DNN transfer | 87.27% ± 0.14 |

The CNN beats the DNN on MNIST while using about 5× fewer parameters. Transfer learning from MNIST *hurt* performance on Fashion-MNIST: stroke and arc features learned from digits do not carry over well to clothing textures and shapes.

The full analysis, with training curves, is in the [report](report/report_gr.pdf) (in Greek).

## Repository structure

```
notebooks/q1_dnn_vs_cnn_mnist.ipynb   # Question 1: saves erotima1.csv and best_DNN.h5 / best_CNN.h5
report/report_gr.pdf                  # written report covering Q1 and Q2 (Greek)
requirements.txt
```

## How to run

Open the notebook in Google Colab, preferably with a GPU runtime, and run all cells. MNIST downloads automatically through Keras.

## Authors

- **Stylianos Zapartas** (ics24040)
- **Dimitra Bazouki** (ics24116)

Department of Applied Informatics, University of Macedonia, Thessaloniki, Greece.
