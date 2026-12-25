import unittest
import experiment as e
from audit import coverage


class Tests(unittest.TestCase):
    def test_boundary_labels(self):
        for pref, score, expected in [('lean_direct', .5, 0), ('lean_tool', 2.5, 1),
                                      ('direct', 1, None), ('tool', 2, None)]:
            self.assertEqual(e.label(dict(preference=pref, pref_score=score)), expected)

    def test_last_tool_and_timezone(self):
        history = [dict(role='tool', name='x', time='2020-01-01T00:00:00Z'),
                   dict(role='tool', name='x', time='2020-01-01T01:10:00+01:00'),
                   dict(role='user', time='2020-01-01T00:20:00Z')]
        tools = [dict(function=dict(name='x', description='Real-time updates'))]
        self.assertEqual(e.features(history, tools), (600, True))

    def test_can_learn_distinct_thresholds(self):
        train = [('a', 5, True, 0), ('a', 10, True, 1),
                 ('b', 300, False, 0), ('b', 600, False, 1)]
        test = [('c', 10, True, 1), ('d', 10, False, 0)]
        pred, cuts = e.evaluate(train, test)
        self.assertEqual((cuts['fast'], cuts['other']), (10, 600))
        self.assertEqual([r[3] for r in pred], [1, 0])

    def test_no_overlap(self):
        with self.assertRaisesRegex(ValueError, 'Overlapping'):
            e.evaluate([('s', 5, True, 1)], [('s', 6, True, 0)])

    def test_benchmark(self):
        raw = [r for s in e.HASH for r in e.load(s)]
        self.assertEqual(len(raw), 5592)
        ages = [e.features(r['history'], r['function'])[0] for r in raw]
        self.assertEqual(coverage(ages)['below_600_max'], 363)
        self.assertEqual(coverage(ages)['at_least_600_min'], 3603)
        train, test = [e.prepare(e.load(s)) for s in e.HASH]
        self.assertEqual((len(train), len(test)), (1947, 1069))
        pred, cuts = e.evaluate(train, test)
        self.assertEqual(cuts['global_ties'], [600, 1800, 3600])
        self.assertEqual(e.counts(pred, 2), [387, 636, 40, 6])
        self.assertTrue(all(a == b for _, _, a, b in pred))
