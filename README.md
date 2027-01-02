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

## Errata and Clarification

During a post-publication review of our experimental records, we identified the following errors in the paper. After locating and verifying the original W&B records, we made the following corrections.

- **Table 1.** For FLDetector against Fang on CIFAR-10, the AAR should read **60 rounds instead of 0** under the same nominal detection window used for Scaling. The [original W&B run](https://forge.coreweave.com/wandb/yueqix/926_fldetector_cifar10/runs/pqayixk7) ([log](logs/pqayixk7/output.log#L996-L1007)) shows that all malicious clients were excluded starting in round 60, as in the [Scaling run](https://forge.coreweave.com/wandb/yueqix/926_fldetector_cifar10/runs/4jpyb0go) ([log](logs/4jpyb0go/output.log#L1027-L1039)).
- **Figure 5(f).** We located the original W&B runs for FLAME under the Scaling attack at [10%](https://forge.coreweave.com/wandb/yueqix/931_cifar100.280.110.1/runs/noegb1e1) ([log](logs/noegb1e1/output.log#L1940-L1942)), [50%](https://forge.coreweave.com/wandb/yueqix/931_cifar100.280.110.5/runs/91hyttlq) ([log](logs/91hyttlq/output.log#L3368-L3370)), and [100%](https://forge.coreweave.com/wandb/yueqix/922_cifar10/runs/9gyz2ieh) ([log](logs/9gyz2ieh/output.log#L8791-L8793)) client participation. The test accuracies were **56.96%, 57.23%, and 56.92%** instead of **59.97%, 56.77%, and 48.01%**, respectively. The published figure repeated the FLDetector values from Figure 4(f).
- **Table 8.** For FLTrust on FashionMNIST, the [original Min-Max run](https://forge.coreweave.com/wandb/yueqix/929_fmnist0.280.111/runs/3jouerpv) ([log](logs/3jouerpv/output.log)) yielded **66.91% ADACC instead of 87.03%** and **19.75% AFPR instead of 18.01%**. The published values came from the [MPAF run](https://forge.coreweave.com/wandb/yueqix/929_fmnist0.280.111/runs/3j0xebhe) ([log](logs/3j0xebhe/output.log)).
- **Tables 5 and 6.** We verified that the model used **three convolutional layers** with 128 output channels each and **average pooling**, as implemented in the [released code](codes/models.py#L342-L415). Tables 5 and 6 incorrectly describe two convolutional layers with max pooling.
- **Table 2 and Figures 2(g), 3(g), 4(g), and 5(g).** For FLAME against DBA on CIFAR-10 under the default settings, the ASR should read **0.16% instead of 0.15%**. The [original W&B run](https://forge.coreweave.com/wandb/yueqix/922_cifar10/runs/7jhofu6b/logs) ([log](logs/7jhofu6b/output.log#L8791-L8794)) recorded an ASR of 0.15555…% at round 500. We mistakenly truncated this value during data entry instead of rounding it to two decimal places.

We apologize for these errors and any confusion they may have caused.

All corrections to the reported experimental results concern baseline methods. They do not affect the reported performance of our method, FedREDefense, or the paper’s main conclusions. As reported in Table 1, FedREDefense achieves **0 AAR** (lower is better), **100% DACC** (higher is better), **0% FPR** (lower is better), and **0% FNR** (lower is better). In these experiments, FedREDefense never aggregated a malicious client’s update into the global model and correctly classified all benign and malicious clients.

[Original W&B runs, training logs and metric summaries](logs/)

## Acknowledgement
We would like to give credit to the following repositories for their code and resources that we used in our project:

- [DYNAFED: Tackling Client Data Heterogeneity with Global Dynamics](https://github.com/pipilurj/DynaFed)
- [Dataset Distillation by Matching Training Trajectories
](https://github.com/GeorgeCazenavette/mtt-distillation) 
