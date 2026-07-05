import os
import sys
import unittest

import matplotlib
matplotlib.use("Agg")  # headless backend so no window is opened

import numpy as np

from inspect import getsourcefile
current_path = os.path.dirname(os.path.abspath(getsourcefile(lambda: 0)))
import_path = os.path.abspath(os.path.join(current_path, ".."))
if import_path not in sys.path:
    sys.path.append(import_path)

from lib import plotting


class _FakeSpace(object):
    def __init__(self):
        self.low = np.array([-1.0, -1.0])
        self.high = np.array([1.0, 1.0])


class _FakeEnv(object):
    def __init__(self):
        self.observation_space = _FakeSpace()


class _FakeEstimator(object):
    def predict(self, s):
        return np.array([0.1, 0.2, 0.3])


class PlottingTest(unittest.TestCase):
    def test_episode_stats_namedtuple(self):
        stats = plotting.EpisodeStats(episode_lengths=[1, 2], episode_rewards=[3, 4])
        self.assertEqual(stats.episode_lengths, [1, 2])
        self.assertEqual(stats.episode_rewards, [3, 4])

    def test_plot_episode_stats_returns_three_figures(self):
        stats = plotting.EpisodeStats(
            episode_lengths=np.arange(30),
            episode_rewards=np.arange(30) * 0.5,
        )
        fig1, fig2, fig3 = plotting.plot_episode_stats(
            stats, smoothing_window=5, noshow=True)
        for fig in (fig1, fig2, fig3):
            self.assertIsNotNone(fig)

    def test_plot_value_function_runs(self):
        V = {}
        for x in range(12, 15):
            for y in range(1, 4):
                V[(x, y, False)] = float(x + y)
                V[(x, y, True)] = float(x - y)
        # Should execute without raising under the Agg backend.
        plotting.plot_value_function(V, title="Test")

    def test_plot_cost_to_go_runs(self):
        env = _FakeEnv()
        estimator = _FakeEstimator()
        plotting.plot_cost_to_go_mountain_car(env, estimator, num_tiles=4)


if __name__ == "__main__":
    unittest.main()
