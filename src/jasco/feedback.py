"""Independent audit draws and the smooth schedule used at alpha=5%."""
import math
import numpy as np

def uniforms(seed, n):
    return np.random.default_rng(np.random.SeedSequence([20261031, seed, 7301])).random(n)

def smooth_audit(k):
    scale = 50 / ((.30-.05) * math.sqrt(math.pi)/2)
    return .05 + (.30-.05)*math.exp(-(k/scale)**2)
