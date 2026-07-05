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

from lib.envs.cliff_walking import CliffWalkingEnv, UP, RIGHT, DOWN, LEFT


class CliffWalkingEnvTest(unittest.TestCase):
    def setUp(self):
        self.env = CliffWalkingEnv()

    def test_shape_and_spaces(self):
        self.assertEqual(self.env.shape, (4, 12))
        self.assertEqual(self.env.nS, 48)
        self.assertEqual(self.env.nA, 4)

    def test_cliff_mask(self):
        # Bottom row between the start and goal is the cliff.
        self.assertTrue(self.env._cliff[3, 1:-1].all())
        self.assertFalse(self.env._cliff[3, 0])   # start
        self.assertFalse(self.env._cliff[3, 11])  # goal
        self.assertFalse(self.env._cliff[0, :].any())

    def test_start_state_distribution(self):
        start = np.ravel_multi_index((3, 0), self.env.shape)
        self.assertEqual(self.env.isd[start], 1.0)
        self.assertEqual(self.env.isd.sum(), 1.0)

    def test_stepping_into_cliff_gives_big_penalty_and_done(self):
        # From the start (3, 0), moving RIGHT lands on the cliff.
        start = np.ravel_multi_index((3, 0), self.env.shape)
        _, next_state, reward, done = self.env.P[start][RIGHT][0]
        self.assertEqual(reward, -100.0)
        self.assertTrue(done)

    def test_normal_step_reward(self):
        start = np.ravel_multi_index((3, 0), self.env.shape)
        _, _, reward, done = self.env.P[start][UP][0]
        self.assertEqual(reward, -1.0)
        self.assertFalse(done)

    def test_reaching_goal_is_done(self):
        # Cell just above the goal is (2, 11); moving DOWN reaches the goal.
        above_goal = np.ravel_multi_index((2, 11), self.env.shape)
        _, next_state, reward, done = self.env.P[above_goal][DOWN][0]
        self.assertEqual(next_state, np.ravel_multi_index((3, 11), self.env.shape))
        self.assertEqual(reward, -1.0)
        self.assertTrue(done)

    def test_limit_coordinates_clamps(self):
        self.assertEqual(list(self.env._limit_coordinates([-1, -1])), [0, 0])
        self.assertEqual(list(self.env._limit_coordinates([99, 99])), [3, 11])

    def test_edges_stay_in_grid(self):
        top_left = np.ravel_multi_index((0, 0), self.env.shape)
        self.assertEqual(self.env.P[top_left][UP][0][1], top_left)
        self.assertEqual(self.env.P[top_left][LEFT][0][1], top_left)

    def test_render_human_writes_grid(self):
        self.env.s = np.ravel_multi_index((3, 0), self.env.shape)
        buf = io.StringIO()
        with redirect_stdout(buf):
            self.env._render(mode="human")
        text = buf.getvalue()
        self.assertIn("x", text)
        self.assertIn("C", text)
        self.assertIn("T", text)

    def test_render_close_returns_none(self):
        self.assertIsNone(self.env._render(close=True))


if __name__ == "__main__":
    unittest.main()
