import os
import sys
import unittest

import numpy as np

from inspect import getsourcefile
current_path = os.path.dirname(os.path.abspath(getsourcefile(lambda: 0)))
import_path = os.path.abspath(os.path.join(current_path, "../.."))
if import_path not in sys.path:
    sys.path.append(import_path)

from lib.envs.discrete import DiscreteEnv


def make_two_state_env():
    """A tiny deterministic 2-state, 2-action chain.

    Action 0 always moves to state 0, action 1 always moves to state 1.
    Reaching state 1 is terminal and gives reward +1, everything else -1.
    """
    nS, nA = 2, 2
    P = {
        0: {
            0: [(1.0, 0, -1.0, False)],
            1: [(1.0, 1, 1.0, True)],
        },
        1: {
            0: [(1.0, 0, -1.0, False)],
            1: [(1.0, 1, 1.0, True)],
        },
    }
    isd = np.array([1.0, 0.0])  # always start in state 0
    return DiscreteEnv(nS, nA, P, isd)


class DiscreteEnvTest(unittest.TestCase):
    def test_init_sets_members(self):
        env = make_two_state_env()
        self.assertEqual(env.nS, 2)
        self.assertEqual(env.nA, 2)
        self.assertEqual(env.action_space.n, 2)
        self.assertEqual(env.observation_space.n, 2)
        self.assertIsNone(env.lastaction)

    def test_reset_respects_initial_state_distribution(self):
        env = make_two_state_env()
        for _ in range(20):
            self.assertEqual(env.reset(), 0)

    def test_reset_clears_last_action(self):
        env = make_two_state_env()
        env.reset()
        env.step(1)
        self.assertIsNotNone(env.lastaction)
        env.reset()
        self.assertIsNone(env.lastaction)

    def test_reset_returns_python_int(self):
        env = make_two_state_env()
        self.assertIsInstance(env.reset(), int)

    def test_step_transition_and_reward(self):
        env = make_two_state_env()
        env.reset()
        state, reward, done, info = env.step(1)
        self.assertEqual(state, 1)
        self.assertEqual(reward, 1.0)
        self.assertTrue(done)
        self.assertAlmostEqual(info["prob"], 1.0)
        self.assertEqual(env.s, 1)
        self.assertEqual(env.lastaction, 1)

    def test_step_returns_python_int_state(self):
        env = make_two_state_env()
        env.reset()
        state, _, _, _ = env.step(0)
        self.assertIsInstance(state, int)

    def test_seed_makes_sampling_reproducible(self):
        env = make_two_state_env()
        first = env.seed(123)
        self.assertIsInstance(first, list)

        # Build a stochastic env so seeding actually influences the sample.
        P = {0: {0: [(0.5, 0, 0.0, False), (0.5, 1, 0.0, True)]},
             1: {0: [(1.0, 1, 0.0, True)]}}
        isd = np.array([1.0, 0.0])

        env_a = DiscreteEnv(2, 1, P, isd)
        env_a.seed(42)
        env_a.reset()
        seq_a = [env_a.reset() for _ in range(5)] + [env_a.step(0)[0] for _ in range(5)]

        env_b = DiscreteEnv(2, 1, P, isd)
        env_b.seed(42)
        env_b.reset()
        seq_b = [env_b.reset() for _ in range(5)] + [env_b.step(0)[0] for _ in range(5)]

        self.assertEqual(seq_a, seq_b)


if __name__ == "__main__":
    unittest.main()
