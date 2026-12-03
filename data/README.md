# Cached judge outputs

The three `.npz` files contain aligned, per-item outputs from JEV 1.13.0 and DeepSeek v4.1 Flash. Load them with `numpy.load(path, allow_pickle=False)` or `jasco.data.load_data`.

| File | Items | Domains |
|---|---:|---|
| `ppe.npz` | 1,547 | instruction, knowledge, mathematics, STEM |
| `rmbench.npz` | 1,097 | chat, mathematics, safety-refuse, safety-response |
| `rewardbench2.npz` | 1,863 | Factuality, Precise IF, Math, Safety, Focus, Ties |

Every field has one entry per item in the same fixed row order:

| Field | Meaning |
|---|---|
| `ids`, `domains` | Stable item identifiers and domain names |
| `qj`, `qs` | Native JEV and Strong confidence, in [0.5, 1] |
| `choice_j`, `choice_s` | Verdicts, encoded A=0 and B=1 |
| `gold` | Reference verdict, encoded A=0 and B=1 |
| `ej`, `es` | Error indicators against the reference verdict, 0=correct and 1=incorrect |
| `resolved_j`, `resolved_s` | Whether the corresponding verdict is resolved |

These caches include reference labels for evaluation. During replay, the policy reads correctness labels only after the current decision requests feedback. Strong scores enter the policy only on actual escalations. The runner validates cache shapes, confidence ranges, and agreement between verdicts, errors, and reference labels.

RewardBench 2 uses the paper's fixed pairwise adaptation: one chosen/rejected pair per prompt, including its six domains. Error measures disagreement with that pair's reference preference. The cached gold labels follow the fixed candidate presentation order.

Dataset papers:

- PPE: Frick et al., [How to Evaluate Reward Models for RLHF](https://proceedings.iclr.cc/paper_files/paper/2025/hash/2e01083b381b4865919b4915ef32e3d2-Abstract-Conference.html), ICLR 2025.
- RM-Bench: Liu et al., [RM-Bench: Benchmarking Reward Models of Language Models with Subtlety and Style](https://arxiv.org/abs/2410.16184), ICLR 2025.
- RewardBench 2: Malik et al., [RewardBench 2: Advancing Reward Model Evaluation](https://arxiv.org/abs/2506.01937), 2025.
