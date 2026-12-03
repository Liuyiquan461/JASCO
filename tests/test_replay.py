import unittest
from dataclasses import replace
from types import SimpleNamespace
import numpy as np
from threadpoolctl import threadpool_limits
from jasco.data import load_data
from jasco.experiments import COUNT_FIELDS, baseline, domain_block_order, run_policy, summarize, verify_online
from jasco.cascade import CurrentRoutingStrongHistory, NativeConfidence, GRID


class ReplayTests(unittest.TestCase):
    def test_single_judges_observe_current_score_but_not_hidden_gold(self):
        with threadpool_limits(limits=1):
            d = load_data('ppe')
            for method in ('selective_jev', 'selective_deepseek'):
                original = baseline(d, 20261028, method, 0)
                np.testing.assert_array_equal(original['s_history_calls_at_gate'], np.arange(1, len(d.ids)+1))
                hidden = original['order'][~original['label_observed']]
                modified = replace(d, ej=d.ej.copy(), es=d.es.copy())
                modified.ej[hidden] = 1-modified.ej[hidden]
                modified.es[hidden] = 1-modified.es[hidden]
                replayed = baseline(modified, 20261028, method, 0)
                for name in original:
                    np.testing.assert_allclose(original[name], replayed[name], rtol=0, atol=0, equal_nan=True)

    def test_strong_candidates_follow_current_j_routing_without_deleting_calls(self):
        history = CurrentRoutingStrongHistory('max')
        history.jmodel = SimpleNamespace(count=0)
        for jq, resolved, sq in ((.95, True, .99), (.6, True, .96), (.99, False, .97)):
            history.observe(jq, resolved, sq, True)
        slot = int(np.flatnonzero(np.isclose(GRID, .95))[0])
        for gate, expected in ((.9, 2), (.5, 1), (.99, 3)):
            history.jgate = gate
            counts, risks, supported = history.candidates(NativeConfidence(), None)
            self.assertTrue(supported)
            self.assertEqual(counts[slot], expected)
            self.assertEqual(history.calls.sum(), 3)
            self.assertEqual(history.q, [.99, .96, .97])

    def test_error_pools_counts_instead_of_averaging_replay_rates(self):
        common = dict(dataset='ppe', experiment='main', method='jasco',
            alpha=.05, n=100, n_total=100, upgrades=0, audits=0,
            rejections=0, gold=0, initial_gold=0)
        rows = [dict(common, seed=1, outputs=1, errors=1, rejections=99, gold=99),
                dict(common, seed=2, outputs=99, errors=0, rejections=1, gold=1)]
        result, = summarize(rows)
        self.assertEqual(result['repeats'], 2)
        self.assertEqual(result['errors'], 1)
        self.assertEqual(result['outputs'], 100)
        self.assertAlmostEqual(result['risk'], .01)
        self.assertAlmostEqual(result['coverage'], .5)
        self.assertAlmostEqual(result['total_gold'], .5)
        pooled = {k: sum(row[k] for row in rows) for k in COUNT_FIELDS}
        pooled.update(dataset='ppe', experiment='main', method='jasco', repeats=2)
        self.assertEqual(summarize([pooled]), [result])

    def test_hidden_labels_and_uncalled_strong_scores_do_not_change_decisions(self):
        with threadpool_limits(limits=1):
            d = load_data('ppe')
            original = run_policy(d, 20261028)
            ix = original['order']
            hidden = ix[~original['label_observed']]
            uncalled = ix[~original['upgraded']]
            modified = replace(d, ej=d.ej.copy(), es=d.es.copy(), qs=d.qs.copy(),
                               resolved_s=d.resolved_s.copy())
            modified.ej[hidden] = 1-modified.ej[hidden]
            modified.es[hidden] = 1-modified.es[hidden]
            modified.qs[uncalled] = .500123
            modified.resolved_s[uncalled] = False
            replayed = run_policy(modified, 20261028)
            for name in original:
                np.testing.assert_allclose(original[name], replayed[name], rtol=0, atol=0, equal_nan=True)

    def test_both_adaptive_gates_use_the_nonnegative_decaying_budget(self):
        with threadpool_limits(limits=1):
            d = load_data('ppe')
            t = run_policy(d, 20261028)
            budget = np.maximum(0., .05-.1/np.sqrt(np.arange(1, len(d.ids)+1)))
            np.testing.assert_array_equal(t['search_alpha'], budget)
            np.testing.assert_array_equal(t['search_alpha'][:4], np.zeros(4))
            jn, je = t['j_candidate_n'], t['j_candidate_errors']
            self.assertTrue(np.all(je <= budget*jn+1e-10))
            known = t['supported']
            self.assertTrue(known.any())
            self.assertTrue(np.all(t['system_risk'][known] <= budget[known]+1e-10))

    def test_domain_block_order_groups_domains_and_preserves_online_invariants(self):
        with threadpool_limits(limits=1):
            d = load_data('ppe')
            order = domain_block_order(d, 20261028)
            self.assertEqual(len(order), len(d.ids))
            self.assertEqual(len(set(order.tolist())), len(d.ids))
            dom_seq = [d.domains[i] for i in order]
            transitions = sum(a != b for a, b in zip(dom_seq, dom_seq[1:]))
            self.assertEqual(transitions, len(set(d.domains)) - 1)
            t = run_policy(d, 20261028, order=order)
            verify_online(d, t, 20261028, order=order)

    def test_fixed_strong_gate_keeps_jev_adaptive(self):
        with threadpool_limits(limits=1):
            d = load_data('ppe')
            t = run_policy(d, 20261028, 'fixed_strong')
            np.testing.assert_array_equal(t['tau_s'], np.full(len(d.ids), .95))
            self.assertGreater(len(np.unique(t['tau_j'])), 1)
            self.assertGreater(t['s_train_before'][-1], 0)


if __name__ == '__main__':
    unittest.main()
