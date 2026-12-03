"""Reproduce the paper's five main-body experiment groups at alpha=5%."""
import os
for _key in ('OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'OMP_NUM_THREADS'):
    os.environ.setdefault(_key, '1')

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import replace
import json
from pathlib import Path
import numpy as np
from threadpoolctl import threadpool_limits
from .data import DATASETS, load_data, repository_root
from .cascade import replay
from .feedback import smooth_audit, uniforms
from .perturbations import transform


def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def domain_block_order(d, seed):
    rng = np.random.default_rng(seed)
    doms = sorted(set(d.domains))
    idx_by_dom = {dom: [] for dom in doms}
    for i, dom in enumerate(d.domains):
        idx_by_dom[dom].append(i)
    blocks = []
    for dom in rng.permutation(doms):
        arr = np.array(idx_by_dom[dom], dtype=int)
        rng.shuffle(arr)
        blocks.append(arr)
    return np.concatenate(blocks)


def run_policy(d, seed, variant='jasco', *, order=None):
    options = dict(j_gate_scale='calibrated', s_risk_mode='max',
        s_gate_timing='after_score', s_history_mode='direct',
        filter_s_history=True, risk_margin_c=.1,
        review_schedule=smooth_audit, review_uniforms=uniforms(seed, len(d.ids)))
    if variant == 'without_calibration':
        options.update(learn_j=False, learn_s=False, j_risk_mode='native', s_confidence_mode='native')
    elif variant == 'fixed_thresholds':
        options['fixed_thresholds'] = (.95, .95)
    elif variant == 'fixed_jev':
        options['fixed_j_threshold'] = .95
    elif variant == 'fixed_strong':
        options['fixed_s_threshold'] = .95
    elif variant == 'audit_all':
        options['review_scope'] = 'all'
    elif variant.startswith('audit_'):
        options.update(review_schedule=None, review_rate=int(variant.split('_')[1])/100)
    elif variant != 'jasco':
        raise ValueError(variant)
    ix = np.random.default_rng(seed).permutation(len(d.ids)) if order is None else order
    return replay(d, ix, .05, **options)[0]


def baseline(d, seed, method, budget, *, order=None):
    from .baselines import at, cse_policy, entropy, scope_threshold, standalone
    ix = np.random.default_rng(seed).permutation(len(d.ids)) if order is None else order
    n = len(ix)
    trace = dict(order=ix, output=np.ones(n, bool), upgraded=np.zeros(n, bool),
        audited=np.zeros(n, bool), label_observed=np.zeros(n, bool))
    if method in ('jev', 'deepseek', 'fixed_cascade'):
        trace['upgraded'] = (np.ones(n, bool) if method == 'deepseek' else
            ~(d.resolved_j[ix] & (d.qj[ix]+1e-12 >= .95)) if method == 'fixed_cascade'
            else np.zeros(n, bool))
    elif method in ('selective_jev', 'selective_deepseek'):
        effective = standalone(d, 'j' if method == 'selective_jev' else 's')
        trace = replay(effective, ix, .05, s_history_mode='direct',s_risk_mode='max',
            s_gate_timing='after_score', risk_margin_c=.1,
            review_schedule=smooth_audit,review_uniforms=uniforms(seed,n))[0]
        # The selective JEV control uses JEV alone, even though the shared
        # selector operates on its internal second-stage score field.
        trace['upgraded'][:] = method == 'selective_deepseek'
    elif method == 'at':
        a = at(d.qs[ix], d.es[ix], uniforms(seed, n), .05)
        trace.update(a, upgraded=np.ones(n, bool), label_observed=a['gold'])
    elif method in ('cse', 'scope'):
        cal, test = ix[:budget], ix[budget:]
        if method == 'cse':
            up, out, gates = cse_policy(d, cal, test)
            extra = dict(thresholds=gates)
        else:
            scores = entropy(d.qs)
            gate = scope_threshold(scores[cal], d.es[cal])
            up, out = np.ones(len(test), bool), scores[test] <= gate
            extra = dict(entropy_threshold=np.asarray(gate))
        trace = dict(order=test, output=out, upgraded=up, audited=np.zeros(len(test), bool),
            label_observed=np.zeros(len(test), bool), **extra)
    else:
        raise ValueError(method)
    return trace


def measure(d, t, dataset, experiment, method, seed, budget=0):
    ix, out, up = t['order'], t['output'], t['upgraded']
    err = np.where(up, d.es[ix], d.ej[ix])
    audits = int(t['audited'].sum())
    gold = budget if budget else int(t['label_observed'].sum())
    return dict(dataset=dataset, experiment=experiment, method=method, seed=seed, alpha=.05,
        n=len(ix), n_total=len(d.ids), outputs=int(out.sum()), errors=int(err[out].sum()),
        upgrades=int(up.sum()), audits=audits, rejections=int((~out).sum()), gold=gold,
        initial_gold=budget)


def verify_online(d, t, seed, *, order=None):
    ix, out, up, gold = t['order'], t['output'], t['upgraded'], t['label_observed']
    expected = np.random.default_rng(seed).permutation(len(d.ids)) if order is None else order
    np.testing.assert_array_equal(ix, expected)
    np.testing.assert_array_equal(out, t['intended_output'])
    np.testing.assert_array_equal(gold, t['audited'] | ~out)
    np.testing.assert_array_equal(t['gold_before'], np.r_[0, np.cumsum(gold)[:-1]])
    np.testing.assert_array_equal(t['s_history_calls_at_gate'], np.cumsum(up))
    np.testing.assert_array_equal(t['audited'], uniforms(seed, len(ix)) < t['audit_probability'])
    assert not t['gold_before'][0]


def worker(job):
    dataset, experiment, method, seed, budget = job
    d = load_data(dataset)
    order = domain_block_order(d, seed) if experiment == 'domain_shift' else None
    with threadpool_limits(limits=1):
        if experiment == 'confidence' and method in ('spread','noise'):
            q, _ = transform(d.qj, d.resolved_j, method, 'ppe')
            d = replace(d, qj=q)
            trace = run_policy(d, seed)
        elif method == 'smooth':
            trace = run_policy(d, seed)
        elif method == 'jasco' or experiment in ('confidence', 'threshold', 'audit'):
            trace = run_policy(d, seed, method, order=order)
        else:
            trace = baseline(d, seed, method, budget, order=order)
    if method == 'jasco' or experiment in ('confidence', 'threshold', 'audit'):
        verify_online(d, trace, seed, order=order)
    return measure(d, trace, dataset, experiment, method, seed,
                   budget if method in ('cse', 'scope') else 0)


COUNT_FIELDS = ('n', 'n_total', 'outputs', 'errors', 'upgrades',
                'audits', 'rejections', 'gold', 'initial_gold')


def summarize(rows):
    """Pool replay counts before computing each method's final rates."""
    result = []
    for key in sorted({(r['dataset'], r['experiment'], r['method']) for r in rows}):
        group = [r for r in rows if (r['dataset'], r['experiment'], r['method']) == key]
        sums = {k: sum(r[k] for r in group) for k in COUNT_FIELDS}
        n, m = sums['n'], sums['outputs']
        result.append(dict(dataset=key[0], experiment=key[1], method=key[2],
            repeats=sum(r.get('repeats', 1) for r in group), alpha=.05,
            **sums, risk=sums['errors']/m if m else None, coverage=m/n,
            upgrade_rate=sums['upgrades']/n, audit_gold=sums['audits']/n,
            reject_gold=0. if sums['initial_gold'] else (sums['gold']-sums['audits'])/n,
            total_gold=sums['gold']/sums['n_total']))
    return result


def terminal_table(summary):
    datasets = dict(ppe='PPE', rmbench='RM-Bench', rewardbench2='RewardBench 2')
    experiments = dict(main='Main result', domain_shift='Non-stationary domain-block arrivals',
        confidence='Confidence and calibration', threshold='Adaptive thresholding', audit='Audit budget')
    labels = dict(jev='JEV', deepseek='DeepSeek', fixed_cascade='Fixed cascade',
        selective_jev='Selective JEV', selective_deepseek='Selective DeepSeek',
        at='AT', cse='CSE', scope='SCOPE', jasco='JASCO',
        without_calibration='Without calibration', fixed_thresholds='Fixed thresholds',
        fixed_jev='Fixed JEV gate', fixed_strong='Fixed Strong gate',
        smooth='Smooth', audit_all='Smooth (audit-all)',
        spread='Spread', noise='Noise',
        audit_0='Audit 0%', audit_5='Audit 5%', audit_10='Audit 10%')
    main_order = ['jev', 'deepseek', 'fixed_cascade', 'selective_jev',
                  'selective_deepseek', 'at', 'cse', 'scope', 'jasco']
    domain_order = ['cse', 'scope', 'jasco']
    lines = []
    for experiment, dataset in sorted({(r['experiment'], r['dataset']) for r in summary}):
        rows = [r for r in summary if (r['experiment'], r['dataset']) == (experiment, dataset)]
        if experiment == 'main':
            rows.sort(key=lambda r: main_order.index(r['method']))
        elif experiment == 'domain_shift':
            rows.sort(key=lambda r: domain_order.index(r['method']))
        lines.append(f"{experiments[experiment]} | {datasets[dataset]} | "
                     f"{rows[0]['repeats']} repeats | alpha={100*rows[0]['alpha']:g}%")
        cells = [[labels.get(r['method'], r['method']),
                  *['n/a' if r[k] is None else f'{100*r[k]:.3f}'
                    for k in ('risk', 'coverage', 'upgrade_rate', 'audit_gold', 'total_gold')]] for r in rows]
        headers = ['Method', 'Error (%)', 'Coverage (%)', 'Escalation (%)', 'Audit (%)', 'Gold (%)']
        widths = [max(len(row[i]) for row in [headers, *cells]) for i in range(len(headers))]
        def format_row(row):
            return '  '.join(value.ljust(width) if i == 0 else value.rjust(width)
                             for i, (value, width) in enumerate(zip(row, widths)))
        lines.append(format_row(headers))
        lines.append('  '.join('-'*width for width in widths))
        lines.extend(format_row(row) for row in cells)
        lines.append('')
    return '\n'.join(lines)


def make_jobs(experiment, datasets, methods, seeds, config):
    jobs = []
    allowed = {m for g in config['experiments'].values() for m in g['methods']}
    if methods and set(methods)-allowed:
        raise ValueError(f'Unknown methods: {sorted(set(methods)-allowed)}')
    groups = tuple(config['experiments']) if experiment == 'all' else (experiment,)
    for group in groups:
        for ds in datasets:
            if ds not in config['experiments'][group]['datasets']:
                continue
            variants = config['experiments'][group]['methods']
            if methods:
                variants = [v for v in variants if v in methods]
            budgets = config['domain_shift_budgets'] if group == 'domain_shift' else config['offline_budgets']
            for method in variants:
                for seed in seeds:
                    jobs.append((ds, group, method, seed, budgets[ds]))
    if not jobs:
        raise ValueError('No jobs match the dataset, experiment, and method selection')
    return jobs


def run_command(args):
    config = read_json(repository_root() / 'configs/paper.json')
    if args.workers < 1:
        raise ValueError('Use at least one worker')
    datasets = args.datasets or list(DATASETS)
    seeds = list(range(config['seed_start'], config['seed_start']+config['repeats']))
    jobs = make_jobs(args.experiment, datasets, args.methods, seeds, config)
    if any(job[2] == 'cse' for job in jobs):
        try:
            import torch
        except ImportError as exc:
            raise RuntimeError('CSE requires the baselines extra: pip install -e ".[baselines]"') from exc
    pooled = {}
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for future in as_completed([pool.submit(worker, job) for job in jobs]):
            row = future.result()
            key = tuple(row[k] for k in ('dataset', 'experiment', 'method'))
            if key not in pooled:
                pooled[key] = dict(dataset=key[0], experiment=key[1], method=key[2],
                                   repeats=0, **{k: 0 for k in COUNT_FIELDS})
            pooled[key]['repeats'] += 1
            for field in COUNT_FIELDS:
                pooled[key][field] += row[field]
    summary = summarize(list(pooled.values()))
    print(terminal_table(summary))
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    run = commands.add_parser('run', help='Replay cached judge outputs')
    run.add_argument('--experiment', choices=['main', 'domain_shift', 'confidence', 'threshold', 'audit', 'all'], default='main')
    run.add_argument('--datasets', nargs='+', choices=DATASETS)
    run.add_argument('--methods', nargs='+')
    run.add_argument('--workers', type=int, default=4)
    run.set_defaults(func=run_command)
    args = parser.parse_args()
    args.func(args)


if __name__ == '__main__':
    main()
