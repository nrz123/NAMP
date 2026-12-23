"""Contracts shared by the R211–R214 experiment entry points."""

import pickle
import unittest

from experiments import flight211, flight212, flight212_run, flight213, flight213_run, flight214


class FlightProtocolTests(unittest.TestCase):
    def test_rounds_retain_seed_order_and_checkpoint_lineage(self):
        for module, source, checkpoints in (
            (flight211, "r210", (7,)),
            (flight212, "p3", (7,)),
            (flight213, "scalar", (4, 7, 10, 12)),
            (flight214, "centered", (2, 4, 6, 8, 10, 12)),
        ):
            study = module.study
            with self.subTest(round=module.ROOT.name):
                self.assertEqual(study.source.name, source)
                self.assertEqual(study.checkpoints, checkpoints)
                self.assertIs(study.banks, module.BANKS)
                for offset, group in enumerate(module.GROUPS):
                    tasks = module.tasks(group)
                    first = module.TEST.start - 200 + offset
                    self.assertEqual([s for s, _ in tasks], list(range(first, first + 28, 2)))
                    self.assertEqual([t for _, t in tasks[:7]], [t for _, t in tasks[7:]])
                    self.assertFalse(set(module.TEST).intersection(s for s, _ in tasks))

    def test_workers_reference_their_own_module_bank(self):
        # The pool serializes its callable. Binding a study via partial copies
        # the bank, leaving the flight function with a different dictionary.
        for runner in (flight212_run, flight213_run):
            self.assertIs(pickle.loads(pickle.dumps(runner.run_stream)), runner.run_stream)
        banks = [m.BANKS for m in (flight211, flight212, flight213, flight214)]
        self.assertEqual(len({id(b) for b in banks}), len(banks))
