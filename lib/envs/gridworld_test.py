import io
import os
import sys
import unittest
from contextlib import redirect_stdout

import numpy as np

from inspect import getsourcefile
current_path = os.path.dirname(os.path.abspath(getsourcefile(lambda: 0)))
import_path = os.path.abspath(os.path.join(current_path, "../.."))
if import_path not in sys.path:
    sys.path.append(import_path)

from lib.envs.gridworld import GridworldEnv, UP, RIGHT, DOWN, LEFT


class GridworldEnvTest(unittest.TestCase):
    def test_default_shape_and_spaces(self):
        env = GridworldEnv()
        self.assertEqual(env.shape, [4, 4])
        self.assertEqual(env.nS, 16)
        self.assertEqual(env.nA, 4)

    def test_custom_shape(self):
        env = GridworldEnv(shape=[3, 5])
        self.assertEqual(env.nS, 15)

    def test_invalid_shape_raises(self):
        with self.assertRaises(ValueError):
            GridworldEnv(shape=[4])
        with self.assertRaises(ValueError):
            GridworldEnv(shape=5)

    def test_uniform_initial_state_distribution(self):
        env = GridworldEnv()
        np.testing.assert_allclose(env.isd, np.ones(16) / 16)

    def test_terminal_states_are_absorbing(self):
        env = GridworldEnv()
        for terminal in (0, env.nS - 1):
            for action in (UP, RIGHT, DOWN, LEFT):
                prob, next_state, reward, done = env.P[terminal][action][0]
                self.assertEqual(prob, 1.0)
                self.assertEqual(next_state, terminal)
                self.assertEqual(reward, 0.0)
                self.assertTrue(done)

    def test_non_terminal_reward_is_negative_one(self):
        env = GridworldEnv()
        _, _, reward, _ = env.P[5][UP][0]
        self.assertEqual(reward, -1.0)

    def test_edges_stay_in_place(self):
        env = GridworldEnv()
        # State 4 is on the left edge of a 4x4 grid; LEFT should not move it.
        self.assertEqual(env.P[4][LEFT][0][1], 4)
        # State 1 is on the top edge; UP stays put.
        self.assertEqual(env.P[1][UP][0][1], 1)
        # State 7 is on the right edge; RIGHT stays put.
        self.assertEqual(env.P[7][RIGHT][0][1], 7)
        # State 13 is on the bottom edge; DOWN stays put.
        self.assertEqual(env.P[13][DOWN][0][1], 13)

    def test_interior_transitions(self):
        env = GridworldEnv()
        s = 5  # interior cell of 4x4 grid
        self.assertEqual(env.P[s][UP][0][1], s - 4)
        self.assertEqual(env.P[s][DOWN][0][1], s + 4)
        self.assertEqual(env.P[s][LEFT][0][1], s - 1)
        self.assertEqual(env.P[s][RIGHT][0][1], s + 1)

    def test_transition_into_terminal_sets_done(self):
        env = GridworldEnv()
        # State 1, moving LEFT reaches terminal state 0.
        _, next_state, _, done = env.P[1][LEFT][0]
        self.assertEqual(next_state, 0)
        self.assertTrue(done)

    def test_render_human_matches_layout(self):
        env = GridworldEnv()
        env.s = 5
        buf = io.StringIO()
        with redirect_stdout(buf):
            env._render(mode="human")
        text = buf.getvalue()
        self.assertIn("T", text)
        self.assertIn("x", text)
        self.assertEqual(text.count("\n"), 4)

    def test_render_close_returns_none(self):
        env = GridworldEnv()
        self.assertIsNone(env._render(close=True))


if __name__ == "__main__":
    unittest.main()
