"""Candidate-tail risk estimates and pointwise fallback."""
import numpy as np
from .calibration import Calibrator
EPS = 1e-12
GRID = np.round(np.linspace(.5, 1., 51), 2)
KINDS = ("native", "logistic")

class RiskModel:
    def __init__(self, kind):
        if kind not in KINDS:
            raise ValueError(kind)
        self.kind = kind
        self.count = 0
        self.calibrator = Calibrator('logistic') if kind == 'logistic' else None

    def parameters(self):
        ab = self.calibrator.theta if self.calibrator is not None else [1., 0.]
        return np.r_[0., ab]

    def predict(self, q):
        q = np.atleast_1d(q)
        raw = 1-q
        if self.kind == 'logistic' and self.count:
            return np.maximum(raw, 1-self.calibrator.predict(q))
        return raw

    def update(self, q, error):
        if error not in (0, 1):
            raise ValueError('A revealed binary correctness label is required')
        self.count += 1
        if self.calibrator is not None:
            return self.calibrator.update(q, 1-error)
        return dict(fit_n=self.count)


def select_gate(model, previous_errors, previous_outputs, alpha=.1):
    allowance = alpha*(previous_outputs+1)-previous_errors
    feasible = np.flatnonzero(model.predict(GRID) <= allowance+EPS)
    return (float(GRID[feasible[0]]) if len(feasible) else np.inf), float(allowance)


def select_tail(model, observed_q, alpha=.1):
    q = np.asarray(observed_q)
    if not len(q):
        gate, _ = select_gate(model, 0., 0, alpha)
        return gate, 0, np.nan
    number = np.searchsorted(GRID-EPS, q, side='right')-1
    counts = np.bincount(number, minlength=len(GRID))[::-1].cumsum()[::-1]
    errors = np.bincount(number, weights=model.predict(q), minlength=len(GRID))[::-1].cumsum()[::-1]
    risks = np.divide(errors, counts, out=np.full(len(GRID), np.nan), where=counts > 0)
    feasible = np.flatnonzero((counts > 0) & (risks <= alpha+EPS))
    if not len(feasible):
        gate, _ = select_gate(model, 0., 0, alpha)
        return gate, 0, np.nan
    j = feasible[np.flatnonzero(counts[feasible] == counts[feasible].max())[-1]]
    return float(GRID[j]), int(counts[j]), float(risks[j])
