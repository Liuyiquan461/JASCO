"""Main-table baselines; offline methods use a fixed labeled prefix."""
import math
import bisect
from functools import lru_cache
from dataclasses import replace
import numpy as np
from scipy.special import xlogy
from scipy.stats import beta
ETA=.01
GAMMA=.05

@lru_cache(None)
def cp_upper(k, n, delta=.05):
    return float(beta.ppf(1-delta, k+1, n-k)) if n and k < n else 1.


@lru_cache(None)
def official_cp_upper(k, n, delta):
    # Match the original torch arithmetic before scipy.stats.binom.cdf floors
    # its count. For example float32(8/246)*246 is 7.9999995, not integer 8.
    # Using exact integer counts here changes the official threshold sequence.
    import torch
    effective = float((torch.tensor(k)/torch.tensor(n))*torch.tensor(n))
    return cp_upper(math.floor(effective), n, delta)


def official_samples(d, indices):
    samples={'JEV':[],'Strong':[]}
    for i in indices:
        gold=int(d['choice_s'][i]) ^ int(d['es'][i])
        for model,key in [('JEV','j'),('Strong','s')]:
            q=float(d['q'+key][i]);choice=int(d['choice_'+key][i])
            probs=[0.,0.]
            if d['resolved_'+key][i]:
                probs[choice]=q;probs[1-choice]=1-q
            samples[model].append(dict(instruction=f'item-{int(i)}',outputs=['A','B'],preferences={'gold':gold+1},probs=probs))
    return samples

def entropy(q):
    q = np.asarray(q, float)
    return -xlogy(q, q)-xlogy(1-q, 1-q)


def scope_threshold(scores, errors, alpha=.05):
    """Eq. (5): search every tied calibration breakpoint, not first failure.

    Candidate thresholds are distinct calibration scores plus ln(2), the
    all-accept endpoint. Empty feasibility means abstain everywhere.
    """
    candidates = np.unique(np.r_[scores, np.log(2.)])
    order = np.argsort(scores, kind='stable')
    sizes = np.searchsorted(scores[order], candidates, side='right')
    losses = np.r_[0., np.cumsum(np.asarray(errors)[order]-alpha)][sizes]
    feasible = np.flatnonzero(losses <= -1.+1e-12)
    return float(candidates[feasible[-1]]) if len(feasible) else -np.inf

def at(q,e,u,alpha,eta=ETA,gamma=GAMMA):
    n=len(q);tau=.5
    score=np.empty(n);threshold=np.empty(n);pi=np.empty(n);gold=np.zeros(n,bool);out=np.zeros(n,bool)
    for t in range(n):
        s=float(q[t])
        score[t]=s;threshold[t]=tau;out[t]=s>=tau
        pi[t]=gamma if out[t] else 1.;gold[t]=u[t]<pi[t]
        if gold[t]:
            # Hidden correctness is read only inside this feedback branch.
            loss=float(e[t])
            tau+=eta*(1-pi[t]-alpha)*loss/pi[t]
    return dict(score=score,tau=threshold,pi=pi,gold=gold,output=out,audited=gold&out)

def standalone(d,judge):
    q,e,choice,resolved=(d.qj,d.ej,d.choice_j,d.resolved_j) if judge=='j' else (d.qs,d.es,d.choice_s,d.resolved_s)
    n=len(d.ids)
    return replace(d,qj=np.full(n,.5),ej=np.zeros(n,np.int8),choice_j=np.full(n,-1,np.int8),
        resolved_j=np.zeros(n,bool),qs=q.copy(),es=e.copy(),choice_s=choice.copy(),
        resolved_s=resolved.copy())


def cse_policy(data, calibration, test, alpha=.05):
    """Execute the official two-stage calibration and application methods."""
    from . import _cse

    class MemoizedStats(_cse.SelectiveClassificationUtil):
        def __init__(self, cal_phats, cal_yhats, cal_labels, delta):
            order = np.argsort(cal_phats.numpy())[::-1]
            self.negative_q = (-cal_phats.numpy()[order]).tolist()
            self.cum_errors = np.r_[0, np.cumsum(
                (cal_yhats.numpy()[order] != cal_labels.numpy()[order]).astype(int))]
            super().__init__(cal_phats, cal_yhats, cal_labels, delta)

        def n_lambda(self, lam):
            return bisect.bisect_right(self.negative_q, -float(np.float32(float(lam))))

        def selective_risk_upper_bound(self, lam):
            n = self.n_lambda(lam)
            return official_cp_upper(int(self.cum_errors[n]), n, self.delta)

    # Restore the module global after use, so repeated calls do not stack subclasses.
    original = _cse.SelectiveClassificationUtil
    _cse.SelectiveClassificationUtil = MemoizedStats
    try:
        model = _cse.CascadedClassifier(['JEV', 'Strong'],
            official_samples(data.arrays(), calibration), alpha, .1)
        *_, evaluators = model.apply_decision_rule(
            official_samples(data.arrays(), test), ['JEV', 'Strong'])
    finally:
        _cse.SelectiveClassificationUtil = original
    selected = evaluators.numpy()
    return selected != 0, selected >= 0, np.asarray([float(x) for x in model.lambda_hats])
