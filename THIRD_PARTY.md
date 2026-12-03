# Baseline sources and attribution

JASCO's cascade, calibration, replay, and experiment tooling are the method implementation in this repository. The main comparison also includes the following methods.

- **Fixed cascade:** the native-confidence escalation pattern discussed in Li et al., [JEV-as-a-Judge: Accept When Confident, Escalate When Unsure](https://arxiv.org/abs/2609.26550v6). This experiment fixes the first-stage gate at 0.95.
- **AT:** Gibbs et al., [Reliable AI-Assisted Decisions via Selective Auditing](https://arxiv.org/abs/2610.31662v1). `baselines.at` implements the native-confidence online threshold update. Accepted audits remain AI reports; abstentions and audits both count toward Gold.
- **CSE:** Jung, Brahman, and Choi, [Trust or Escalate: LLM Judges with Provable Guarantees for Human Agreement](https://arxiv.org/abs/2407.18370). `_cse.py` retains the cached-data statistical, calibration, and application methods from the local Cascaded Selective Evaluation checkout. Its Git origin is [Liuyiquan461/One-Shot-Routing-LLM-Judge](https://github.com/Liuyiquan461/One-Shot-Routing-LLM-Judge), base commit `a66ede33aa9537b145c8c18dc30d51d09687e3c1`, with the local binary-preference label adapter used for the paper. Model-loading and inference methods are omitted. The source snapshot contained no LICENSE file; this repository does not assign a new license to those methods.
- **SCOPE:** Badshah, Emami, and Sajjad, [SCOPE: Selective Conformal Optimized Pairwise LLM Judging](https://arxiv.org/abs/2602.13110v4). `baselines.scope_threshold` implements the risk condition over the cached binary preference-entropy scores described in the paper protocol.

Dataset papers and cache details are listed in `data/README.md`. Their source attributions remain applicable to the cached evaluation artifacts.
