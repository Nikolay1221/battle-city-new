import unittest

import numpy as np

from battle_city_env import BattleCityEnv


class ApproachRewardTest(unittest.TestCase):
    def test_shortest_reachable_path(self):
        grid = np.zeros((5, 6), dtype=np.uint8)
        grid[1:, 2] = 200
        # The enemy on the other side of the wall is closer in a straight line.
        targets = {(3, 4), (0, 0)}
        closer = BattleCityEnv._moved_closer
        self.assertTrue(closer(grid, (1, 4), (1, 3), targets))
        self.assertFalse(closer(grid, (1, 3), (1, 4), targets))
        self.assertFalse(closer(grid, (1, 3), (1, 3), targets))
        self.assertFalse(closer(grid, (1, 4), (1, 3), set()))
        grid[0, 2] = 200
        self.assertFalse(closer(grid, (1, 4), (1, 3), {(3, 4)}))

    def test_reward_difference_on_same_emulator_trajectory(self):
        enabled = BattleCityEnv(reward_config={'distance': 0.02})
        self.addCleanup(enabled.close)
        disabled = BattleCityEnv(reward_config={'distance': 0.0})
        self.addCleanup(disabled.close)
        enabled.reset(seed=42)
        disabled.reset(seed=42)
        bonuses = 0
        for _ in range(100):
            # Move up and fire on Stage 1; both environments receive identical input.
            obs, reward, done, truncated, info = enabled.step(6)
            control, base_reward, end, timeout, base_info = disabled.step(6)
            np.testing.assert_array_equal(obs, control)
            self.assertEqual((done, truncated), (end, timeout))
            self.assertEqual(base_info['path_reward'], 0.0)
            self.assertIn(info['path_reward'], (0.0, 0.02))
            self.assertAlmostEqual(reward - base_reward, info['path_reward'])
            bonuses += info['path_reward'] > 0
            if done or truncated:
                break
        self.assertGreater(bonuses, 0)
        enabled.reset(seed=42)
        self.assertIsNone(enabled.path_origin)


if __name__ == '__main__':
    unittest.main()
