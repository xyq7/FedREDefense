# W&B run records

[Run IDs, timestamps and metrics (CSV)](wandb-extract.csv)

This extract preserves the original `startedAt` values from `wandb-metadata.json` and the Unix `_timestamp` values (seconds) and metrics from `wandb-summary.json`. The start times have no explicit time zone suffix. Blank cells indicate absent fields. `NaN` appears as recorded by W&B.

Each run ID matches a log directory. The CSV omits launch arguments, usernames and machine details.

| Experiment | Original W&B run | Training log |
|---|---|---|
| Table 1 · CIFAR-10 · FLDetector · Fang | [pqayixk7](https://forge.coreweave.com/wandb/yueqix/926_fldetector_cifar10/runs/pqayixk7) | [output.log](pqayixk7/output.log#L996-L1007) |
| Table 1 · Scaling · Figure 4(f) · FLDetector · 1 local epoch | [4jpyb0go](https://forge.coreweave.com/wandb/yueqix/926_fldetector_cifar10/runs/4jpyb0go) | [output.log](4jpyb0go/output.log) |
| Figure 4(f) · FLDetector · 2 local epochs | [1h0ayt9u](https://forge.coreweave.com/wandb/yueqix/931_cifar100.280.121/runs/1h0ayt9u) | [output.log](1h0ayt9u/output.log) |
| Figure 4(f) · FLDetector · 5 local epochs | [sauqy0pt](https://forge.coreweave.com/wandb/yueqix/931_cifar100.280.151/runs/sauqy0pt) | [output.log](sauqy0pt/output.log) |
| Figure 5(f) · FLAME · 10% participation | [noegb1e1](https://forge.coreweave.com/wandb/yueqix/931_cifar100.280.110.1/runs/noegb1e1) | [output.log](noegb1e1/output.log) |
| Figure 5(f) · FLAME · 50% participation | [91hyttlq](https://forge.coreweave.com/wandb/yueqix/931_cifar100.280.110.5/runs/91hyttlq) | [output.log](91hyttlq/output.log) |
| Figure 5(f) · FLAME · 100% participation | [9gyz2ieh](https://forge.coreweave.com/wandb/yueqix/922_cifar10/runs/9gyz2ieh) | [output.log](9gyz2ieh/output.log) |
| Table 8 · FLTrust · Min-Max | [3jouerpv](https://forge.coreweave.com/wandb/yueqix/929_fmnist0.280.111/runs/3jouerpv) | [output.log](3jouerpv/output.log) |
| Table 8 · FLTrust · MPAF | [3j0xebhe](https://forge.coreweave.com/wandb/yueqix/929_fmnist0.280.111/runs/3j0xebhe) | [output.log](3j0xebhe/output.log) |
| Table 2 and Figures 2(g)–5(g) · CIFAR-10 · FLAME · DBA | [7jhofu6b](https://forge.coreweave.com/wandb/yueqix/922_cifar10/runs/7jhofu6b) | [output.log](7jhofu6b/output.log#L8791-L8794) |

The Fang log (`pqayixk7`) omits a local directory path in one warning. The CSV covers the original eight runs and excludes the later additions for Fang (`pqayixk7`) and DBA (`7jhofu6b`).
