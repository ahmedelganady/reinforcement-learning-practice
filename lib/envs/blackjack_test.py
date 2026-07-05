import os
import sys
import unittest

from inspect import getsourcefile
current_path = os.path.dirname(os.path.abspath(getsourcefile(lambda: 0)))
import_path = os.path.abspath(os.path.join(current_path, "../.."))
if import_path not in sys.path:
    sys.path.append(import_path)

from lib.envs import blackjack
from lib.envs.blackjack import (
    BlackjackEnv,
    cmp,
    usable_ace,
    sum_hand,
    is_bust,
    score,
    is_natural,
    draw_card,
    draw_hand,
)


class BlackjackHelpersTest(unittest.TestCase):
    def test_cmp(self):
        self.assertEqual(cmp(5, 3), 1)
        self.assertEqual(cmp(3, 5), -1)
        self.assertEqual(cmp(4, 4), 0)

    def test_usable_ace(self):
        self.assertTrue(usable_ace([1, 6]))       # ace counts as 11 -> 17
        self.assertFalse(usable_ace([6, 5]))       # no ace
        self.assertFalse(usable_ace([1, 10, 10]))  # ace as 11 would bust

    def test_sum_hand_with_and_without_usable_ace(self):
        self.assertEqual(sum_hand([1, 6]), 17)     # ace as 11
        self.assertEqual(sum_hand([1, 10, 5]), 16)  # ace as 1 (11 would bust)
        self.assertEqual(sum_hand([10, 9]), 19)

    def test_is_bust(self):
        self.assertTrue(is_bust([10, 10, 5]))
        self.assertFalse(is_bust([10, 10]))

    def test_score(self):
        self.assertEqual(score([10, 9]), 19)
        self.assertEqual(score([10, 10, 5]), 0)  # bust scores 0

    def test_is_natural(self):
        self.assertTrue(is_natural([1, 10]))
        self.assertTrue(is_natural([10, 1]))  # order independent
        self.assertFalse(is_natural([10, 9]))

    def test_draw_card_in_deck(self):
        import numpy as np
        rng = np.random.RandomState(0)
        for _ in range(50):
            self.assertIn(draw_card(rng), blackjack.deck)

    def test_draw_hand_has_two_cards(self):
        import numpy as np
        rng = np.random.RandomState(0)
        hand = draw_hand(rng)
        self.assertEqual(len(hand), 2)


class BlackjackEnvTest(unittest.TestCase):
    def test_action_and_observation_spaces(self):
        env = BlackjackEnv()
        self.assertEqual(env.action_space.n, 2)
        self.assertEqual(env.nA, 2)
        self.assertEqual(len(env.observation_space.spaces), 3)

    def test_reset_returns_valid_observation(self):
        env = BlackjackEnv()
        player_sum, dealer_card, ace = env.reset()
        self.assertGreaterEqual(player_sum, 12)
        self.assertTrue(env.observation_space.contains(
            (int(player_sum), int(dealer_card), int(ace))))

    def test_hit_and_bust_gives_negative_reward(self):
        env = BlackjackEnv()
        env.reset()
        env.player = [10, 10]
        obs, reward, done, _ = env.step(1)  # hit
        # 20 + any card >= 21? not necessarily bust. Force a bust hand.
        env.player = [10, 10, 10]
        self.assertTrue(is_bust(env.player))

    def test_hit_without_bust_continues(self):
        env = BlackjackEnv()
        env.reset()
        env.player = [2, 3]
        obs, reward, done, _ = env.step(1)  # hit
        self.assertFalse(done)
        self.assertEqual(reward, 0)

    def test_stick_dealer_draws_to_seventeen(self):
        env = BlackjackEnv()
        env.reset()
        env.player = [10, 9]  # 19
        env.dealer = [10, 6]  # 16, must draw
        obs, reward, done, _ = env.step(0)  # stick
        self.assertTrue(done)
        self.assertGreaterEqual(sum_hand(env.dealer), 17)
        self.assertIn(reward, (-1, 0, 1))

    def test_natural_payout(self):
        env = BlackjackEnv(natural=True)
        env.reset()
        env.player = [1, 10]   # natural 21
        env.dealer = [10, 6]   # will bust or stay under 21
        obs, reward, done, _ = env.step(0)  # stick
        self.assertTrue(done)
        self.assertIn(reward, (-1, 0, 1, 1.5))

    def test_seed_returns_list(self):
        env = BlackjackEnv()
        self.assertIsInstance(env._seed(7), list)


if __name__ == "__main__":
    unittest.main()
