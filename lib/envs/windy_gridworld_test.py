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

from lib.envs.windy_gridworld import WindyGridworldEnv, UP, RIGHT, DOWN, LEFT


class WindyGridworldEnvTest(unittest.TestCase):
    def setUp(self):
        self.env = WindyGridworldEnv()

    def test_shape_and_spaces(self):
        self.assertEqual(self.env.shape, (7, 10))
        self.assertEqual(self.env.nS, 70)
        self.assertEqual(self.env.nA, 4)

    def test_start_state_distribution(self):
        start = np.ravel_multi_index((3, 0), self.env.shape)
        self.assertEqual(self.env.isd[start], 1.0)
        self.assertEqual(self.env.isd.sum(), 1.0)

    def test_every_step_costs_one(self):
        for a in (UP, RIGHT, DOWN, LEFT):
            for s in range(self.env.nS):
                self.assertEqual(self.env.P[s][a][0][2], -1.0)

    def test_no_wind_column_moves_normally(self):
        # Column 0 has no wind, so moving RIGHT from (3, 0) goes to (3, 1).
        start = np.ravel_multi_index((3, 0), self.env.shape)
        expected = np.ravel_multi_index((3, 1), self.env.shape)
        self.assertEqual(self.env.P[start][RIGHT][0][1], expected)

    def test_wind_pushes_agent_upward(self):
        # Wind depends on the *current* cell. Column 3 has wind strength 1, so
        # moving RIGHT from (3, 3) goes to column 4 and the wind lifts the agent
        # up one row: (3, 3) + (0, 1) + (-1, 0) = (2, 4).
        current = np.ravel_multi_index((3, 3), self.env.shape)
        _, next_state, _, _ = self.env.P[current][RIGHT][0]
        self.assertEqual(next_state, np.ravel_multi_index((2, 4), self.env.shape))

    def test_strong_wind_pushes_two_rows(self):
        # Column 6 has wind strength 2. Moving UP from (3, 6) stays in column 6
        # and rises three rows total: (3, 6) + (-1, 0) + (-2, 0) = (0, 6).
        current = np.ravel_multi_index((3, 6), self.env.shape)
        _, next_state, _, _ = self.env.P[current][UP][0]
        self.assertEqual(next_state, np.ravel_multi_index((0, 6), self.env.shape))

    def test_goal_is_terminal(self):
        # (3, 8) has wind strength 1; moving LEFT reaches column 7 which then
        # blows the agent up two rows to the goal (3, 7)... verify done flag
        # for a transition that ends on the goal cell.
        found_done = False
        for s in range(self.env.nS):
            for a in (UP, RIGHT, DOWN, LEFT):
                _, next_state, _, done = self.env.P[s][a][0]
                if next_state == np.ravel_multi_index((3, 7), self.env.shape):
                    self.assertTrue(done)
                    found_done = True
        self.assertTrue(found_done)

    def test_limit_coordinates_clamps(self):
        self.assertEqual(list(self.env._limit_coordinates([-5, -5])), [0, 0])
        self.assertEqual(list(self.env._limit_coordinates([99, 99])), [6, 9])

    def test_render_human_writes_grid(self):
        self.env.s = np.ravel_multi_index((3, 0), self.env.shape)
        buf = io.StringIO()
        with redirect_stdout(buf):
            self.env._render(mode="human")
        text = buf.getvalue()
        self.assertIn("x", text)
        self.assertIn("T", text)

    def test_render_close_returns_none(self):
        self.assertIsNone(self.env._render(close=True))


if __name__ == "__main__":
    unittest.main()
