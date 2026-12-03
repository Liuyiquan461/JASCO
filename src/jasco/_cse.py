"""CSE cached-data methods, adapted from the implementation credited in THIRD_PARTY.md."""
from collections import Counter
from typing import List, Dict, Tuple
import torch
from scipy.optimize import brentq
from scipy.stats import binom

def merge_data(samples: Dict[str, List[Dict]], model_names: List[str]) -> List[Dict]:
    """
    Merge list of outputs from different models into a single list
    """
    # -- prepare `unique_sample_dict`: list of unique samples -- #
    unique_sample_dict = {}
    for model_name in model_names:
        for sample in samples[model_name]:
            sample_key = f"{sample['instruction']}-{sample['outputs']}"

            if sample_key in unique_sample_dict:
                unique_sample_dict[sample_key]["probs"][model_name] = sample["probs"]
            else:
                unique_sample_dict[sample_key] = {
                    "outputs": sample["outputs"],
                    "instruction": sample["instruction"],
                    "preferences": sample["preferences"],
                    "probs": {model_name: sample["probs"]}
                }

    # -- filter samples where probs exist for all models -- #
    merged_samples = []
    for sample in unique_sample_dict.values():
        if len(sample["probs"]) == len(model_names):
            merged_samples.append(sample)

    return merged_samples


def prepare_data(merged_samples: List[Dict], model_names: List[str]) -> Tuple[Dict, Dict, torch.Tensor]:
    """
    Transform `merged_samples` into tensors
    Output:
        phats: Dictionary of predicted probability - e.g. {'mistral-7b-instruct': [[0.8, 0.2, 0.3, ...]}
        yhats: Dictionary of predicted label - e.g. {'mistral-7b-instruct': [1, 0, 0, ...]}
        labels: ground-truth label - e.g. [1, 0, 1, ...]
    """
    labels = []
    # Create `predicted_probs`
    # e.g. {"mistral-7b-instruct": [[0.4, 0.6], ...], "gpt-3.5": [[0.2, 0.8], ...], "gpt-4": [[0.25, 0.75], ...]}
    predicted_probs = {model_name: [] for model_name in model_names}
    for sample in merged_samples:
        human_labels = list(sample["preferences"].values())
        labels.append(Counter(human_labels).most_common(1)[0][0])

        for model_name in model_names:
            predicted_probs[model_name].append(sample["probs"][model_name])

    # Human labels are 1=A, 2=B, and optionally 3=tie. Judge predictions remain
    # binary 0/1, so an accepted tie (zero-based label 2) is always an error.
    labels = torch.Tensor(labels) - 1

    phats, yhats = {}, {}
    for model_name, probs in predicted_probs.items():
        probs = torch.Tensor(probs)
        phats[model_name], yhats[model_name] = torch.max(probs, dim=-1)

    return phats, yhats, labels


class SelectiveClassificationUtil:
    def __init__(self, cal_phats: torch.Tensor, cal_yhats: torch.Tensor, cal_labels: torch.Tensor, delta: float):
        self.cal_phats = cal_phats
        self.cal_yhats = cal_yhats
        self.cal_labels = cal_labels

        # tolerance
        self.delta = delta

        # candidate lambdas: make sure there's data for top bin  生成5000个候选阈值，只保留至少能接受30条calibration样本的阈值
        self.lambdas = torch.Tensor([lam for lam in torch.linspace(0, 1, 5000) if self.n_lambda(lam) >= 30])

    def selective_risk(self, lam: float):#选出phat>=lamada的样本，计算其中yhat!=human_lable的比例
        # compute empirical risk \hat{R}(\lambda) on calibration set
        num_correct = (self.cal_yhats[self.cal_phats >= lam] != self.cal_labels[self.cal_phats >= lam]).sum()
        num_total = (self.cal_phats >= lam).sum()

        return num_correct / num_total

    def selective_risk_upper_bound(self, lam: float):#它不是直接使用经验风险，而是计算真实风险的二项上置信界
        # compute upper bound for empirical risk \hat{R}+(\lambda)

        # upper-bound condition for supremum
        def _upper_bound_condition(r: float, lam: float):
            return binom.cdf(self.selective_risk(lam) * self.n_lambda(lam), self.n_lambda(lam), r) - self.delta

        return brentq(_upper_bound_condition, 0, 0.9999, args=(lam,))

    def n_lambda(self, lam: float):  #计算阈值为lamada的时候有多少calibration样本会被接受
        return (self.cal_phats >= lam).sum()

    def lambda_hat(self, alpha: float):#从最高阈值向最低阈值搜索，每降低一次重新计算风险上界，如果下一步风险上界超过alpha就停下，目标是尽可能风险不超过alpha的前提下尽量降低阈值，提高coverage
        if len(self.lambdas) == 0:
            return 0.

        # prevents null-value
        if self.selective_risk_upper_bound(self.lambdas[-1]) > alpha:
            lam_hat = self.lambdas[-1]
            return lam_hat

        # test from the highest lambda, and stop when infimum condition is met
        for lam in torch.flip(self.lambdas, dims=(-1,)):
            next_lam = lam - 1 / self.lambdas.size(-1)
            if self.selective_risk_upper_bound(next_lam) > alpha:
                lam_hat = lam
                return lam_hat

        # if even the smallest lambda satisfies the condition, return the smallest lambda
        return self.lambdas[0]

class CascadedClassifier:

    def __init__(self, model_names: List[str], calibration_samples: Dict[str, List[Dict]], alpha: float, delta: float):
        self.model_names = model_names
        self.models = []
        self.alpha = alpha
        self.delta = delta
        self.lambda_hats = self.calibrate(calibration_samples, alpha, delta)

    def calibrate(self, calibration_samples: Dict[str, List[Dict]], alpha: float, delta: float) -> List[float]:
        """
        set and return `self.lambda_hats` according to `alpha` and `delta`.
        """
        assert all((model_name in calibration_samples for model_name in self.model_names)), f'Calibration samples should include {self.model_names}.'
        self.alpha = alpha
        self.delta = delta
        merged_samples = merge_data(calibration_samples, self.model_names)
        phats, yhats, labels = prepare_data(merged_samples, self.model_names)
        self.lambda_hats = []
        predicted = torch.zeros_like(labels)
        for name in self.model_names:
            selective_classification_util = SelectiveClassificationUtil(cal_phats=phats[name][~predicted.bool()], cal_yhats=yhats[name][~predicted.bool()], cal_labels=labels[~predicted.bool()], delta=delta)
            if selective_classification_util.lambdas.size(-1) == 0:
                lam_hat = self.lambda_hats[-1]
            else:
                lam_hat = selective_classification_util.lambda_hat(alpha=alpha)
            self.lambda_hats.append(lam_hat)
            predicted[phats[name] >= lam_hat] = 1
        return self.lambda_hats

    def apply_decision_rule(self, test_samples: Dict[str, List[Dict]], model_names: List):
        """
        Given test samples where all evaluations are done by each model, apply the decision rule
        """
        assert all((model_name in test_samples for model_name in self.model_names)), f'Test samples should include {self.model_names}.'
        merged_samples = merge_data(test_samples, self.model_names)
        phats, yhats, labels = prepare_data(merged_samples, self.model_names)
        predictions = torch.ones_like(labels) * -1
        evaluators = torch.ones_like(labels) * -1
        for idx, name in enumerate(model_names):
            evaluated_predictions = torch.logical_and(phats[name] >= self.lambda_hats[idx], evaluators < 0)
            evaluators[evaluated_predictions] = idx
            predictions[evaluated_predictions] = yhats[name][evaluated_predictions].float()
        if torch.sum(evaluators >= 0) > 0:
            evaluator_composition = {name: (torch.sum(evaluators == idx) / evaluators.size(-1)).item() for idx, name in enumerate(model_names)}
            evaluator_composition = {name: composition / sum(evaluator_composition.values()) for name, composition in evaluator_composition.items()}
            selective_acc = (torch.sum(predictions == labels) / torch.sum(evaluators >= 0)).item()
            coverage = (torch.sum(evaluators >= 0) / evaluators.size(-1)).item()
        else:
            evaluator_composition = {name: 0.0 for name in model_names}
            selective_acc = 1.0
            coverage = 0.0
        return (evaluator_composition, selective_acc, coverage, evaluators)
