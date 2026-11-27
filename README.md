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

## Results (figures)

Sample Fashion-MNIST images used in Question 2:

<p align="center"><img src="report/figures/fashion_mnist_samples.png" width="70%"></p>

Training/validation loss and accuracy for the CNN trained from scratch (fold 1):

<p align="center"><img src="report/figures/cnn_from_scratch_fold1_training.png" width="70%"></p>

## Repository structure

```
notebooks/q1_dnn_vs_cnn_mnist.ipynb                  # Question 1: saves erotima1.csv and best_DNN.h5 / best_CNN.h5
notebooks/q2_transfer_learning_fashion_mnist.ipynb   # Question 2: loads the .h5 models and saves erotima2.csv
report/report_gr.pdf                                 # written report covering Q1 and Q2 (Greek)
report/figures/                                      # plots referenced above
requirements.txt
```

## How to run

1. Run `q1_dnn_vs_cnn_mnist.ipynb` in Google Colab, preferably with a GPU runtime. It trains both models on MNIST and saves `best_DNN.h5` and `best_CNN.h5`.
2. Upload those two `.h5` files to the Colab session of `q2_transfer_learning_fashion_mnist.ipynb` and run it.

Both datasets download automatically through Keras.

## Authors

- **Stylianos Zapartas** (ics24040)
- **Dimitra Bazouki** (ics24116)

Department of Applied Informatics, University of Macedonia, Thessaloniki, Greece.
