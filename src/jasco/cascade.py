"""Online two-threshold cascade; labels are revealed after each decision."""
import numpy as np
from scipy.special import expit, logit
from .risk import RiskModel, select_tail, select_gate, EPS
from .calibration import Calibrator
GRID = np.r_[np.round(np.linspace(0, 1, 101), 2), np.inf]
class JRisk(RiskModel):
    def __init__(self, mode):
        super().__init__('native' if mode == 'native' else 'logistic')
        self.mode = mode

    def predict(self, q):
        if self.mode == 'native_risk':
            return 1-np.atleast_1d(q)
        if self.mode == 'calibrated' and self.count:
            return 1-self.calibrator.predict(q)
        return super().predict(q)


class NativeConfidence:
    """Identity scores without clipping or fitting, for a fully native control."""
    def __init__(self):
        self.theta = np.array([1., 0.])
        self.q = []

    def predict(self, q):
        return np.atleast_1d(q).astype(float)


def calibrated_gate(model, observed, alpha, first):
    """Search a fixed 0.01 grid in calibrated confidence coordinates."""
    raw = np.asarray(observed)
    scores = model.calibrator.predict(raw) if model.count else raw
    grid = np.linspace(0., 1., 101)
    risk = model.predict(raw)
    if not first:
        # Histogram suffixes evaluate the same fixed-grid tails in one pass.
        cells = np.searchsorted(grid, scores+EPS, side='right')
        counts = np.bincount(cells, minlength=len(grid)+1)[::-1].cumsum()[::-1][1:]
        errors = np.bincount(cells, weights=risk, minlength=len(grid)+1)[::-1].cumsum()[::-1][1:]
        means = np.divide(errors, counts, out=np.full(len(grid), np.inf), where=counts > 0)
        valid = np.flatnonzero((counts > 0) & (means <= alpha+EPS))
        if len(valid):
            best = valid[counts[valid] == counts[valid].max()]
            return float(grid[best[-1]])
    # The existing pointwise fallback, expressed in calibrated coordinates.
    if model.count:
        a,b = model.calibrator.theta
        if a <= 1e-14:
            score = float(expit(b))
            return 0. if float(model.predict(.5)[0]) <= alpha+EPS else np.inf
        raw_grid = expit((logit(np.clip(grid,1e-6,1-1e-6))-b)/a)
    else:
        raw_grid = grid
    ok = np.flatnonzero(model.predict(raw_grid) <= alpha+EPS)
    return float(grid[ok[0]]) if len(ok) else np.inf


class DirectStrongHistory:
    """Evaluate candidate gates directly on actual Strong calls, without weights."""
    def __init__(self, risk_mode='calibrated'):
        if risk_mode not in ('calibrated', 'max', 'native'):
            raise ValueError('Unknown Strong risk mode')
        self.risk_mode = risk_mode
        self.calls = np.zeros(1, int)
        self.q = []

    def observe(self, qj, resolved_j, qs, resolved_s):
        self.calls[0] += 1
        if resolved_s:
            self.q.append(float(qs))

    def candidates(self, model, target):
        counts = np.zeros(len(GRID))
        errors = counts.copy()
        if self.q:
            p = model.predict(self.q)
            cells = np.searchsorted(GRID-EPS, p, side='right')
            risk = 1-p
            if self.risk_mode == 'max':
                risk = np.maximum(risk, 1-np.asarray(self.q))
            elif self.risk_mode == 'native':
                risk = 1-np.asarray(self.q)
            def suffix(weights):
                values = np.bincount(cells, weights=weights, minlength=len(GRID)+1)
                return np.cumsum(values[::-1])[::-1][1:]
            counts = suffix(np.ones(len(p)))
            errors = suffix(risk)
        return counts, errors, bool(self.calls.sum())


class CurrentRoutingStrongHistory(DirectStrongHistory):
    """Actual Strong calls restricted to the current JEV rejection region."""
    def __init__(self, risk_mode):
        super().__init__(risk_mode)
        self.jq, self.jresolved = [], []
        self.jmodel, self.jgate = None, None

    def observe(self, qj, resolved_j, qs, resolved_s):
        super().observe(qj, resolved_j, qs, resolved_s)
        if resolved_s:
            self.jq.append(qj)
            self.jresolved.append(resolved_j)

    def candidates(self, model, target):
        jq = np.asarray(self.jq)
        scores = self.jmodel.calibrator.predict(jq) if self.jmodel.count else jq
        keep = ~np.asarray(self.jresolved, bool) | (scores+EPS < self.jgate)
        original = self.q
        self.q = np.asarray(original)[keep].tolist()
        try:
            return super().candidates(model, target)
        finally:
            self.q = original


def strong_gate(history, model, target, jn, je, alpha, *, allow_infeasible_j=False):
    sn, se, supported = history.candidates(model, target)
    if not supported or not history.calls.sum():
        return float(1-alpha), dict(supported=False, sn=np.nan, se=np.nan, risk=np.nan,
            predicted_n=np.nan, allowance=np.nan, cold=True)
    n = jn+sn
    risk = np.divide(je+se, n, out=np.zeros(len(n)), where=n > 0)
    feasible = risk <= alpha+EPS
    if not feasible[-1] and not allow_infeasible_j:
        raise RuntimeError('J tail must leave reject-all S feasible')
    if not feasible.any():
        # A fixed J gate can itself exceed the risk budget. Keep that gate fixed
        # and reject Strong if no Strong candidate can restore feasibility.
        return np.inf, dict(supported=True, sn=0., se=0.,
            risk=float(je/jn) if jn else 0., predicted_n=float(jn),
            allowance=float(alpha*jn-je), cold=False)
    best = feasible & np.isclose(n, n[feasible].max(), rtol=0, atol=1e-10)
    k = int(np.flatnonzero(best)[-1])
    return float(GRID[k]), dict(supported=True, sn=float(sn[k]), se=float(se[k]),
        risk=float(risk[k]), predicted_n=float(n[k]), allowance=float(alpha*n[k]-je), cold=False)


def replay(data, order, alpha=.1, *, learn_j=True, learn_s=True,
           review_rate=0., review_uniforms=None, review_schedule=None,
           j_risk_mode=None, j_gate_scale='native',
           s_confidence_mode='calibrated', review_scope='strong', s_risk_mode='calibrated',
           fixed_thresholds=None, s_gate_timing='before_score', s_history_mode='direct',
           fixed_j_threshold=None, filter_s_history=False, risk_margin_c=0., fixed_s_threshold=None):
    # Historical callers retain their original timing. The current paper runner
    # explicitly selects after_score, including the actual current S call once.
    if s_gate_timing not in ('before_score', 'after_score'):
        raise ValueError('Unknown Strong threshold timing')
    if s_history_mode != 'direct':
        raise ValueError('Unknown Strong history mode')
    if filter_s_history and (s_history_mode != 'direct' or s_gate_timing != 'after_score'
                             or j_gate_scale != 'calibrated'):
        raise ValueError('Filtered history requires direct, after-score, calibrated J routing')
    if not 0 < alpha < .5:
        raise ValueError('alpha must be in (0,.5)')
    if not np.isfinite(risk_margin_c) or risk_margin_c < 0:
        raise ValueError('risk_margin_c must be finite and nonnegative')
    if fixed_thresholds is not None and (len(fixed_thresholds) != 2 or
            not all(np.isfinite(x) and 0 <= x <= 1 for x in fixed_thresholds)):
        raise ValueError('Expected two fixed confidence thresholds in [0,1]')
    if fixed_j_threshold is not None:
        if not np.isfinite(fixed_j_threshold) or not 0 <= fixed_j_threshold <= 1:
            raise ValueError('Expected a fixed J threshold in [0,1]')
        if fixed_thresholds is not None:
            raise ValueError('Choose fixed J only or both fixed thresholds')
    if review_scope not in ('strong', 'all'):
        raise ValueError('Audit scope must be strong or all AI outputs')
    if fixed_s_threshold is not None and not 0 <= fixed_s_threshold <= 1:
        raise ValueError('Expected fixed Strong threshold in [0,1]')
    if s_risk_mode not in ('calibrated', 'max', 'native'):
        raise ValueError('Unknown Strong risk mode')
    if s_confidence_mode not in ('native', 'calibrated') or (s_confidence_mode == 'native' and learn_s):
        raise ValueError('Native Strong confidence requires learn_s=False')
    order = np.asarray(order)
    n = len(order)
    if sorted(order.tolist()) != list(range(len(data.ids))):
        raise ValueError('Expected a permutation of the input pool')
    if not 0 <= review_rate <= 1:
        raise ValueError('Invalid audit configuration')
    if review_schedule is not None and not callable(review_schedule):
        raise ValueError('An audit schedule must map past opportunities to a probability')
    if review_rate or review_schedule is not None:
        review_uniforms = np.asarray(review_uniforms)
        if review_uniforms.shape != (n,) or not np.all((review_uniforms >= 0) & (review_uniforms < 1)):
            raise ValueError('Audits require one independent uniform in [0,1) per arrival')
    mode = ('current' if learn_j else 'native') if j_risk_mode is None else j_risk_mode
    if mode not in ('current', 'native', 'calibrated', 'native_risk') or (mode != 'native' and not learn_j):
        raise ValueError('Invalid J risk mode or incompatible learn_j flag')
    jmodel = JRisk(mode)
    smodel = NativeConfidence() if s_confidence_mode == 'native' else Calibrator('logistic')
    history_type = CurrentRoutingStrongHistory if filter_s_history else DirectStrongHistory
    history = history_type(s_risk_mode)
    observed = []
    feedback = jgold = sgold = 0
    opportunities = 0
    audit_opportunities = 0
    fits = []
    t = dict(order=order.copy(), output=np.zeros(n, bool), upgraded=np.zeros(n, bool),
        intended_output=np.zeros(n, bool), audited=np.zeros(n, bool),
        natural_rejection=np.zeros(n, bool), j_train_before=np.zeros(n, int),
        s_train_before=np.zeros(n, int),
        audit_probability=np.zeros(n), s_accept_opportunities_before=np.zeros(n, int),
        audit_opportunities_before=np.zeros(n, int),
        label_observed=np.zeros(n, bool), decision=np.full(n, -1, np.int8),
        tau_j=np.empty(n), tau_s=np.empty(n), j_parameters_before=np.empty((n, 3)),
        s_parameters_before=np.empty((n, 2)), j_gold_before=np.zeros(n, int),
        s_gold_before=np.zeros(n, int), gold_before=np.zeros(n, int),
        predicted_j=np.empty(n), predicted_s=np.full(n, np.nan),
        j_candidate_n=np.zeros(n, int), j_candidate_errors=np.zeros(n),
        s_candidate_n=np.full(n, np.nan), s_candidate_errors=np.full(n, np.nan),
        system_risk=np.full(n, np.nan), system_n=np.full(n, np.nan),
        s_allowance=np.full(n, np.nan), supported=np.zeros(n, bool), fallback=np.zeros(n, bool),
        s_history_calls_at_gate=np.zeros(n, int))
    nominal_alpha = alpha
    t['search_alpha'] = np.full(n, alpha)
    for rank, i in enumerate(order):
        alpha = max(0., nominal_alpha-risk_margin_c/np.sqrt(rank+1))
        t['search_alpha'][rank] = alpha
        qj = float(data.qj[i])
        rj = bool(data.resolved_j[i])
        if rj:
            observed.append(qj)
        if fixed_thresholds is not None:
            gate = float(fixed_thresholds[0])
        elif fixed_j_threshold is not None:
            gate = float(fixed_j_threshold)
        else:
            gate, _, _ = select_tail(jmodel, observed, alpha)
            if rank == 0:
                gate, _ = select_gate(jmodel, 0., 0, alpha)
        if fixed_thresholds is None and fixed_j_threshold is None and j_gate_scale == 'calibrated':
            gate = calibrated_gate(jmodel, observed, alpha, rank == 0)
        oq = np.asarray(observed)
        gate_scores = jmodel.calibrator.predict(oq) if j_gate_scale == 'calibrated' and jmodel.count else oq
        accepted = gate_scores+EPS >= gate
        jn = int(accepted.sum())
        je = float(jmodel.predict(oq[accepted]).sum())
        target = None
        gate_score = float(jmodel.calibrator.predict(qj)[0]) if j_gate_scale == 'calibrated' and jmodel.count else qj
        up = not rj or gate_score+EPS < gate
        if up and s_gate_timing == 'after_score':
            rs = bool(data.resolved_s[i])
            qs = float(data.qs[i])
            history.observe(qj, rj, qs, rs)
        t['s_history_calls_at_gate'][rank] = history.calls.sum()
        if filter_s_history:
            history.jmodel, history.jgate = jmodel, gate
        if fixed_thresholds is not None or fixed_s_threshold is not None:
            sgate = float(fixed_thresholds[1] if fixed_thresholds is not None else fixed_s_threshold)
            info = dict(supported=False, sn=np.nan, se=np.nan, risk=np.nan,
                predicted_n=np.nan, allowance=np.nan, cold=False)
        else:
            sgate, info = strong_gate(history, smodel, target, jn, je, alpha,
                allow_infeasible_j=fixed_j_threshold is not None)
        t['tau_j'][rank] = gate
        t['tau_s'][rank] = sgate
        t['j_parameters_before'][rank] = jmodel.parameters()
        t['s_parameters_before'][rank] = smodel.theta
        t['gold_before'][rank] = feedback
        t['j_gold_before'][rank] = jgold
        t['s_gold_before'][rank] = sgold
        t['j_train_before'][rank] = jmodel.count
        t['s_train_before'][rank] = len(smodel.q)
        t['s_accept_opportunities_before'][rank] = opportunities
        t['audit_opportunities_before'][rank] = audit_opportunities
        t['predicted_j'][rank] = float(jmodel.predict(qj)[0])
        t['j_candidate_n'][rank] = jn
        t['j_candidate_errors'][rank] = je
        for key, field in [('sn', 's_candidate_n'), ('se', 's_candidate_errors'),
            ('risk', 'system_risk'), ('predicted_n', 'system_n'), ('allowance', 's_allowance'),
            ('supported', 'supported'), ('cold', 'fallback')]:
            t[field][rank] = info[key]
        t['upgraded'][rank] = up
        if not up:
            out = True
        else:
            rs = bool(data.resolved_s[i])
            qs = float(data.qs[i])
            p = float(smodel.predict(qs)[0]) if rs else np.nan
            t['predicted_s'][rank] = (max(1-qs, 1-p) if s_risk_mode == 'max' else
                1-qs if s_risk_mode == 'native' else 1-p)
            out = bool(rs and p+EPS >= sgate)
        t['intended_output'][rank] = out
        t['natural_rejection'][rank] = not out
        rate = 0.
        if out and (up or review_scope == 'all'):
            rate = review_rate if review_schedule is None else float(review_schedule(audit_opportunities))
            if not np.isfinite(rate) or not 0 <= rate <= 1:
                raise ValueError('An audit schedule returned an invalid probability')
            audit_opportunities += 1
        if up and out:
            opportunities += 1
        t['audit_probability'][rank] = rate
        audit = bool(rate and review_uniforms[rank] < rate)
        t['audited'][rank] = audit
        # Audits reveal feedback after judging, without withdrawing the verdict.
        t['output'][rank] = out
        if out:
            t['decision'][rank] = data.choice_s[i] if up else data.choice_j[i]
        # All score/label access for S is confined to actual calls. No labels above.
        if up:
            if s_gate_timing == 'before_score':
                history.observe(qj, rj, qs, rs)
        if (not out) or audit:
            t['label_observed'][rank] = True
            feedback += 1
            if rj:
                jgold += 1
                if mode != 'native':
                    fits.append(dict(branch='J', after_rank=rank,
                        **jmodel.update(qj, float(data.ej[i]))))
            if up and rs:
                sgold += 1
                if learn_s:
                    fits.append(dict(branch='S', after_rank=rank,
                           **smodel.update(qs, 1-float(data.es[i]))))
    return t, fits
