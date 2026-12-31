import unittest

from factor_evolution.library.budget import Budget
from factor_evolution.library.records import Records
from fourth.evidence import Fault, Interrupted, invoke

from fe_memory.base import CFG


class Reservation(unittest.TestCase):
    def test_interrupted_budget(self):
        with Records(":memory:", "unit") as store:

            def charge(fault):
                meter = Budget(store.db, "unit", "R1", "fold", CFG["budget"])
                return invoke(
                    meter, "first", {"window": 10}, "expressions", lambda: {"eligible": True}, fault, True
                )

            with self.assertRaises(Interrupted):
                charge(Fault("reserved"))
            self.assertTrue(charge(Fault())["eligible"])
            self.assertTrue(charge(Fault())["eligible"])
            status = Budget(store.db, "unit", "R1", "fold", CFG["budget"]).status()
            self.assertEqual(status["charged"]["expressions"], 1)
            self.assertEqual(status["reserved"]["expressions"], 0)
