"""Monotone logistic calibration with the paper's identity-centered prior."""
import numpy as np
from scipy.optimize import minimize
from scipy.special import expit, logit

def design(qs, qj):
    qs, qj = np.asarray(qs), np.asarray(qj)
    if not np.isfinite(qs).all() or not np.isfinite(qj).all():
        raise ValueError("Missing probability must not be silently imputed.")
    clipped = np.clip(qs, 1e-6, 1-1e-6)
    return np.column_stack([np.log(clipped) - np.log1p(-clipped), (qj-.75)/.25, np.ones(len(qs))])

def fit_calibrator(qs, qj, y, initial, *, use_jev=True):
    """Same convex fit as the existing pilot; verify near-stationary solver exits."""
    x = design(qs, qj)
    if not use_jev:
        x[:,1] = 0.
    y = np.asarray(y, float)
    prior = np.array([1., 0., 0.])
    def objective(theta):
        z, diff = x @ theta, theta-prior
        return float(np.sum(np.logaddexp(0.,z)-y*z)+.5*(diff@diff)), x.T@(expit(z)-y)+diff
    fit = minimize(objective, initial, jac=True, method='L-BFGS-B',
        bounds=[(0.,None),(None,None),(None,None)],
        options={'maxiter':200,'maxls':50,'ftol':1e-12,'gtol':1e-6})
    theta = fit.x.copy()
    newton_steps = 0
    for _ in range(30):
        value, grad = objective(theta)
        projected = grad.copy()
        active = theta[0] <= 1e-12 and grad[0] >= 0
        if active:
            projected[0] = 0
        residual = float(np.max(np.abs(projected)))
        if fit.success or residual <= 1e-6:
            break
        # Polish abnormal line-search exits on the same strongly convex objective.
        probabilities = expit(x @ theta)
        hessian = x.T @ ((probabilities*(1-probabilities))[:,None]*x)+np.eye(3)
        step = -np.linalg.solve(hessian,grad)
        if active or theta[0]+step[0] < 0:
            step[0] = -theta[0]
            step[1:] = np.linalg.solve(hessian[1:,1:],-grad[1:]-hessian[1:,0]*step[0])
        scale = 1.
        for _ in range(40):
            candidate = theta+scale*step
            candidate[0] = max(0.,candidate[0])
            candidate_value, _ = objective(candidate)
            rounding = 32*np.finfo(float).eps*(1+abs(value))
            if candidate_value <= value+1e-4*scale*(grad@step)+rounding:
                theta = candidate
                newton_steps += 1
                break
            scale *= .5
        else:
            break
    value, grad = objective(theta)
    if theta[0] <= 1e-12 and grad[0] >= 0:
        grad[0] = 0
    residual = float(np.max(np.abs(grad)))
    if not np.isfinite(theta).all() or (not fit.success and residual > 1e-6):
        raise RuntimeError(f'Calibration failed: {fit.message}; projected_gradient={residual}')
    return theta, {'objective':value,'iterations':int(fit.nit),
        'solver_success':bool(fit.success),'projected_gradient_max':residual,
        'newton_polish_steps':newton_steps}

class Calibrator:
    def __init__(self, kind='logistic'):
        if kind != 'logistic':
            raise ValueError(kind)
        self.theta = np.array([1., 0.])
        self.q, self.y = [], []

    def predict(self, q):
        z = logit(np.clip(np.atleast_1d(q), 1e-6, 1-1e-6))
        return expit(np.column_stack([z, np.ones(len(z))])@self.theta)

    def update(self, q, y):
        self.q.append(float(q))
        self.y.append(float(y))
        initial = np.array([self.theta[0], 0., self.theta[1]])
        theta, info = fit_calibrator(self.q, np.zeros(len(self.y)), self.y,
                                     initial, use_jev=False)
        self.theta = theta[[0, 2]]
        info.update(parameters=self.theta.tolist(), fit_n=len(self.y),
                    effective_n=float(len(self.y)))
        return info
