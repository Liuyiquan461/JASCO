"""Aligned cached judge scores and reference verdicts."""
from dataclasses import dataclass
from pathlib import Path
import numpy as np

@dataclass
class Data:
    ids: list
    domains: list
    qj: np.ndarray
    qs: np.ndarray
    ej: np.ndarray
    es: np.ndarray
    choice_j: np.ndarray
    choice_s: np.ndarray
    resolved_j: np.ndarray
    resolved_s: np.ndarray

    def arrays(self):
        return {k: getattr(self, k) for k in self.__dataclass_fields__ if k not in ('ids', 'domains')}


DATASETS = ('ppe', 'rmbench', 'rewardbench2')


def repository_root():
    return Path(__file__).resolve().parents[2]


def load_data(dataset, data_dir=None):
    if dataset not in DATASETS:
        raise ValueError(f'Unknown dataset: {dataset}')
    folder = Path(data_dir) if data_dir is not None else repository_root() / 'data'
    with np.load(folder / f'{dataset}.npz', allow_pickle=False) as z:
        arrays = {k: z[k].copy() for k in Data.__dataclass_fields__ if k not in ('ids', 'domains')}
        d = Data(z['ids'].tolist(), z['domains'].tolist(), **arrays)
        gold = z['gold'].copy()
    n = len(d.ids)
    if n != len(set(d.ids)) or len(d.domains) != n:
        raise ValueError('Cache row identities must be unique and aligned')
    for k, a in arrays.items():
        if a.shape != (n,):
            raise ValueError(f'Invalid cache shape for {k}: {a.shape}')
    for judge in ('j', 's'):
        q = getattr(d, 'q'+judge)
        resolved = getattr(d, 'resolved_'+judge)
        choice, error = getattr(d, 'choice_'+judge), getattr(d, 'e'+judge)
        if not np.isfinite(q).all() or not ((q >= .5) & (q <= 1)).all():
            raise ValueError('Cache confidence must be finite and in [0.5,1]')
        if not np.isin(error, [0, 1]).all() or not np.isin(choice[resolved], [0, 1]).all():
            raise ValueError('Cached verdicts and errors must be binary')
        np.testing.assert_array_equal((choice != gold)[resolved], error[resolved])
    return d
