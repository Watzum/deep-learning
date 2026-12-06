# Label-Efficient Image Classification on CIFAR-10

How well can we classify images when only **1–10 % of the training data is labeled**?
This project compares a supervised baseline with a **FixMatch-style semi-supervised** approach on CIFAR-10 and also analyses how well the models' confidence is **calibrated**.

> Course project (Deep Learning, TU Wien) by **Martin Miedl, Emil Watz and Maksim Romanov**.
> 📄 Full report: [`report/Label-Efficient_Image_Classification.pdf`](report/Label-Efficient_Image_Classification.pdf)

---

## Key results

**Semi-supervised learning roughly doubles accuracy at a 1 % label budget (36.3 % → 71.5 %)** and leads to better-calibrated models across all budgets.

| Label budget | Labeled images | Supervised (ResNet-18) | Semi-supervised (WRN-28-2) | Gain |
|---:|---:|---:|---:|---:|
| 1 %  | 450   | 36.32 % | **71.48 %** | +35.16 pp |
| 5 %  | 2,250 | 61.96 % | **85.88 %** | +23.92 pp |
| 10 % | 4,500 | 72.52 % | **87.40 %** | +14.88 pp |

<!-- Add the accuracy plot from the report, e.g.:
![Top-1 accuracy vs. label budget](assets/accuracy_vs_budget.png) -->

### Calibration (Expected Calibration Error, lower is better)

| Label budget | Supervised: before → after TS | Semi-supervised: before → after TS |
|---:|---:|---:|
| 1 %  | 0.4801 → 0.3494 | 0.2077 → **0.1379** |
| 5 %  | 0.2884 → 0.2077 | 0.1028 → **0.0605** |
| 10 % | 0.2157 → 0.1626 | 0.0871 → **0.0507** |

- **Temperature scaling** (T ≈ 1.74–1.86) reduces ECE in every setting without changing accuracy.
- The SSL model at **1 %** labels is already better calibrated (ECE 0.2077) than the supervised model at **10 %** (0.2157).

<!-- ![Reliability diagrams](assets/reliability_ssl.png) -->

### Architecture choice for the baseline (fully supervised)

| Model | Top-1 accuracy |
|---|---:|
| Basic CNN | 79.80 % |
| ResNet-18 | **91.10 %** |

---

## Method

**Data.** The CIFAR-10 training set is split into 45,000 training and 5,000 validation images (fixed seed). Label budgets of 1 / 5 / 10 % of the training images are drawn; the rest is used as unlabeled data. The 10,000-image test set is used only for final evaluation.

**Supervised baseline.** Basic CNN vs. ResNet-18, trained only on the labeled subset (SGD, lr 0.01, momentum 0.9, weight decay 1.25e-4, cosine annealing, 200 epochs, best checkpoint by validation accuracy).

**Semi-supervised (FixMatch-style).** WideResNet-28-2.
For each unlabeled image the model predicts on a *weakly* augmented view (crop + flip). If confidence ≥ **0.90**, the prediction becomes a pseudo-label, and the model is trained to predict it on a *strongly* augmented view (crop + flip + RandAugment).
Loss: `L = L_sup + λ_u · L_unsup` with `λ_u = 1.0` (SGD with Nesterov, lr 0.03, 200 epochs, cosine annealing).

**Evaluation.** Top-1 accuracy, Expected Calibration Error and reliability diagrams, before and after temperature scaling fitted on the validation set.

---

## Repository structure

```
.
├── supervised_pipeline.ipynb        # supervised baseline (labeled data only)
├── semi_supervised_pipeline.ipynb   # FixMatch-style SSL pipeline
├── cifar10_resnet_vs_basicCNN.py    # Basic CNN vs. ResNet-18 comparison
├── resnet_cifar10_*.py              # analysis & supervised-vs-SSL scripts
├── history/                         # training histories of individual runs
├── results/                         # metrics and plots of the experiments
├── report/                          # final project report (PDF)
└── requirements.txt
```

## Getting started

```bash
git clone https://github.com/Watzum/deep-learning.git
cd deep-learning
pip install -r requirements.txt
jupyter notebook   # open supervised_pipeline.ipynb or semi_supervised_pipeline.ipynb
```

CIFAR-10 is downloaded automatically via `torchvision`. A GPU is strongly recommended (200 epochs per run).

---

## Team & contributions

| | |
|---|---|
| **Martin Miedl** | Supervised baseline (Basic CNN, ResNet-18) |
| **Emil Watz** | Semi-supervised pipeline (pseudo-labeling, consistency regularization, WideResNet-28-2) |
| **Maksim Romanov** | Experimental setup, calibration analysis (ECE, temperature scaling, reliability diagrams), evaluation plots |

All major design decisions, experimental results, and conclusions were discussed collaboratively. All three contributed to the report and the presentation.

## Future work

- Supervised WideResNet-28-2 baseline for a like-for-like comparison
- Ablations: confidence threshold, RandAugment strength, λ_u
- Robustness under distribution shift (noise, blur, brightness)
- Contrastive pre-training (e.g. SimCLR v2) and other calibration methods

## References

- Sohn et al. (2020). *FixMatch: Simplifying Semi-Supervised Learning with Consistency and Confidence.* NeurIPS. [arXiv:2001.07685](https://arxiv.org/abs/2001.07685)
- He et al. (2016). *Deep Residual Learning for Image Recognition.* CVPR. [arXiv:1512.03385](https://arxiv.org/abs/1512.03385)
- Zagoruyko & Komodakis (2016). *Wide Residual Networks.* [arXiv:1605.07146](https://arxiv.org/abs/1605.07146)
- Krizhevsky (2009). *Learning Multiple Layers of Features from Tiny Images.*
