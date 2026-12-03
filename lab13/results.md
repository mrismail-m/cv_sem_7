# Lab 13 Results: Vision Transformer (ViT) vs. CNN

**Personalization:** `d1 = 2`, `d2 = 6`, `random_seed = (2 * 10) + 6 = 26`  
**Hardware:** CUDA GPU (Colab)  
**Dataset:** 4-class CIFAR-10 subset (`Airplane`, `Automobile`, `Bird`, `Cat`) — 2,000 training images (500/class), 500 test images (125/class)  
**Notebook:** [lab13_vit_vs_cnn_runned.ipynb](file:///home/groot/Documents/cv_sem_7/lab13/lab13_vit_vs_cnn_runned.ipynb)

---

## 1. Required Results Table

| Evaluation Metric / Experimental Condition | Model A (CNN) | Model B (Mini-ViT) |
| :--- | :---: | :---: |
| **Total Trainable Parameters** | 101,444 | 20,964 |
| **Training Time (10 Epochs)** | 8.85 s | 7.39 s |
| **Accuracy on Original Test Set (%)** | 75.40% | 69.40% |
| **Accuracy on Patch-Shuffled Test Set (%)** | 48.60% | 68.80% |
| **Accuracy Drop ($\Delta$%)** | 26.80% | 0.60% |

---

## 2. Training Progression (10 Epochs)

| Epoch | Model A (CNN) Loss | Model A (CNN) Train Acc | Model B (Mini-ViT) Loss | Model B (Mini-ViT) Train Acc |
| :---: | :---: | :---: | :---: | :---: |
| 1 | 1.1982 | 45.25% | 1.2555 | 43.00% |
| 2 | 0.9270 | 61.85% | 1.1217 | 53.00% |
| 3 | 0.7756 | 68.95% | 1.0714 | 56.65% |
| 4 | 0.6588 | 73.90% | 0.9964 | 59.10% |
| 5 | 0.5707 | 77.10% | 0.9651 | 61.50% |
| 6 | 0.5396 | 78.70% | 0.9224 | 63.40% |
| 7 | 0.5499 | 78.20% | 0.9272 | 62.40% |
| 8 | 0.4467 | 82.90% | 0.8945 | 63.40% |
| 9 | 0.3989 | 84.90% | 0.8832 | 63.95% |
| 10 | 0.3344 | 87.45% | 0.8550 | 65.10% |

---

## 3. Visualizations

### Original vs. 4×4 Patch-Shuffled Test Samples
![Original vs. 4x4 Patch-Shuffled Test Samples](./figures/cell3_out0.png)

- Each `32x32` test image is partitioned into 16 blocks of `8x8` pixels and randomly permuted, introducing sharp artificial edges along block boundaries while keeping local textures inside each `8x8` block intact.

### Training Curves & Test Accuracy Comparison
![Training Curves and Test Accuracy Comparison](./figures/cell7_out1.png)

---

## 4. Empirical Observations

1. **Small-Data Performance & Generalization:** Model A (CNN) outperforms Model B (Mini-ViT) on unshuffled test images (**75.40%** vs. **69.40%**) and reaches **87.45%** training accuracy compared to **65.10%** for Mini-ViT. Built-in convolutional inductive biases (translation equivariance and locality) let the CNN learn faster from 2,000 samples, though CNN shows signs of overfitting (`87.45%` train vs. `75.40%` test), whereas Mini-ViT's test accuracy (`69.40%`) slightly exceeds its training accuracy (`65.10%`) because `dropout=0.1` is active during training and disabled during evaluation.
2. **Patch-Shuffling Robustness:** When `32x32` test images are partitioned into a `4x4` grid of `8x8` blocks and randomly permuted:
   - **Model A (CNN)** drops by **26.80%** (`75.40% -> 48.60%`). Its flattened `128 x 4 x 4 -> Linear(2048, 4)` head expects features at fixed spatial coordinates, and `3x3` convolutions across block boundaries see artificial edges. Despite the drop, it still scores well above the 25% 4-class random baseline by relying on local texture inside the `8x8` blocks.
   - **Model B (Mini-ViT)** drops by only **0.60%** (`69.40% -> 68.80%`). Because Mini-ViT splits the image into `4x4` patches (4 patches fit cleanly inside each `8x8` shuffled block) and was trained for only 10 epochs on 2,000 images, its positional embeddings had not strongly locked onto global layout, leaving global self-attention nearly invariant to block permutation.
3. **Parameter Efficiency & Runtime:** Mini-ViT uses **~4.84x fewer parameters** (`20,964` vs. `101,444`) and trained slightly faster (`7.39 s` vs. `8.85 s` on GPU).
