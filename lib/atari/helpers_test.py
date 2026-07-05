import os
import sys
import unittest

import numpy as np

from inspect import getsourcefile
current_path = os.path.dirname(os.path.abspath(getsourcefile(lambda: 0)))
import_path = os.path.abspath(os.path.join(current_path, "../.."))
if import_path not in sys.path:
    sys.path.append(import_path)

from lib.atari.helpers import (
    AtariEnvWrapper,
    atari_make_initial_state,
    atari_make_next_state,
)


class _FakeALE(object):
    def __init__(self, lives):
        self._lives = lives

    def lives(self):
        return self._lives


class _FakeEnv(object):
    """Minimal stand-in for a gym Atari env used by AtariEnvWrapper."""

    def __init__(self):
        self.ale = _FakeALE(3)
        self.some_attribute = "delegated"
        self._reward = 0.0
        self._done = False
        self._lives_after = 3

    def step(self, action):
        self.ale = _FakeALE(self._lives_after)
        return "next_state", self._reward, self._done, {"action": action}


class AtariEnvWrapperTest(unittest.TestCase):
    def test_getattr_delegates_to_wrapped_env(self):
        env = _FakeEnv()
        wrapper = AtariEnvWrapper(env)
        self.assertEqual(wrapper.some_attribute, "delegated")

    def test_life_loss_ends_episode(self):
        env = _FakeEnv()
        env._lives_after = 2  # lost a life during step
        env._done = False
        wrapper = AtariEnvWrapper(env)
        _, _, done, _ = wrapper.step(0)
        self.assertTrue(done)

    def test_no_life_loss_keeps_done_flag(self):
        env = _FakeEnv()
        env._lives_after = 3  # no life lost
        env._done = False
        wrapper = AtariEnvWrapper(env)
        _, _, done, _ = wrapper.step(0)
        self.assertFalse(done)

    def test_reward_clipped_to_range(self):
        env = _FakeEnv()
        env._reward = 5.0
        wrapper = AtariEnvWrapper(env)
        _, reward, _, _ = wrapper.step(0)
        self.assertEqual(reward, 1)

        env._reward = -5.0
        env.ale = _FakeALE(3)
        _, reward, _, _ = wrapper.step(0)
        self.assertEqual(reward, -1)

    def test_step_passes_action_through(self):
        env = _FakeEnv()
        wrapper = AtariEnvWrapper(env)
        _, _, _, info = wrapper.step(2)
        self.assertEqual(info["action"], 2)


class AtariStateHelpersTest(unittest.TestCase):
    def test_make_initial_state_stacks_four_frames(self):
        frame = np.ones((84, 84), dtype=np.uint8)
        state = atari_make_initial_state(frame)
        self.assertEqual(state.shape, (84, 84, 4))
        self.assertTrue((state == 1).all())

    def test_make_next_state_shifts_frames(self):
        state = np.zeros((84, 84, 4), dtype=np.uint8)
        next_frame = np.ones((84, 84), dtype=np.uint8)
        new_state = atari_make_next_state(state, next_frame)
        self.assertEqual(new_state.shape, (84, 84, 4))
        # Oldest frame dropped, newest frame appended at the end.
        self.assertTrue((new_state[:, :, -1] == 1).all())
        self.assertTrue((new_state[:, :, :-1] == 0).all())


if __name__ == "__main__":
    unittest.main()
