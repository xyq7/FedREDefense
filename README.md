# FedREDefense
The official code for ICML 2024 "[FedREDefense: Defending against Model Poisoning Attacks for Federated Learning using Model Update Reconstruction Error](https://proceedings.mlr.press/v235/xie24c.html)"

![avatar](FedREDefense.png)
## Overview
Federated Learning (FL) faces threats from model poisoning attacks. 
Existing defenses, typically relying on cross-client/global information to mitigate these attacks, fall short when faced with non-IID data distributions and/or a large number of malicious clients.
To address these challenges, we present FedREDefense. Unlike existing methods, it doesn't hinge on similar distributions across clients or a predominant presence of benign clients. 
Instead, it assesses the likelihood that a client's model update is a product of genuine training, solely based on the characteristics of the model update itself.
Our key finding is that model updates stemming from genuine training can be approximately reconstructed with some distilled local knowledge, while those from deliberate handcrafted model poisoning attacks cannot.
Drawing on this distinction, FedREDefense identifies and filters out malicious clients based on the discrepancies in their model update \textbf{R}econstruction \textbf{E}rrors. 
Empirical tests on three benchmark datasets confirm that FedREDefense successfully filters model poisoning attacks in FL—even in scenarios with high non-IID degrees and large numbers of malicious clients.

## Quick Start
Evaluate FedREDefense on three datasets:
> bash ./scripts/cifar10/ours.sh

> bash ./scripts/cinic/ours.sh

> bash ./scripts/FashionMNIST/ours.sh

## Errata

During a post-publication review of our experimental records, we identified the following errors in the paper. After locating and verifying the original training logs and metric summaries, we made the following corrections.

- **Figure 5(f).** Under the Scaling attack, FLAME's test accuracies at 10%, 50%, and 100% client participation were **56.96%, 57.23%, and 56.92%**, respectively.
- **Table 8.** For FLTrust against Min-Max on FashionMNIST, the original run yielded **66.91% ADACC** and **19.75% AFPR**.
- **Tables 5 and 6.** On FashionMNIST, CIFAR-10, and CINIC-10, the model used **three convolutional layers** with 128 output channels each and **average pooling**. The tables incorrectly described two convolutional layers with max pooling.

We apologize for these errors and any confusion they may have caused.

[Training logs and metric summaries](logs/)

## Acknowledgement
We would like to give credit to the following repositories for their code and resources that we used in our project:

- [DYNAFED: Tackling Client Data Heterogeneity with Global Dynamics](https://github.com/pipilurj/DynaFed)
- [Dataset Distillation by Matching Training Trajectories
](https://github.com/GeorgeCazenavette/mtt-distillation) 
