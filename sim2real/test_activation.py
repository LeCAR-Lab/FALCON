"""Offline transition tests. No DDS, hardware or model files required."""
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np

from sim2real.rl_policy.loco_manip.loco_manip import LocoManipPolicy
from sim2real.rl_policy.dec_loco.dec_loco import DecLocomotionPolicy


class ActivationTest(unittest.TestCase):
    def setUp(self):
        def init(p, *args):
            p.config = {}
            p.num_upper_dofs = 1
            p.num_dofs = 2
            p.upper_dof_indices = [1]
            p.default_dof_angles = np.array([0.2, 0.3])

        with patch.object(DecLocomotionPolicy, "__init__", init):
            p = self.p = LocoManipPolicy({}, "")
        p.logger = Mock()
        p.motor_pos_lower_limit_list = p.motor_pos_upper_limit_list = None
        p.command_sender = Mock(no_action=1, kp_level=0.5)
        p.state_processor = SimpleNamespace(robot_state_data=np.zeros((1, 9)))
        p.use_policy_action = p.get_ready_state = False
        p.prepare_obs_for_rl = Mock()
        p.policy_action_scale = 0.25
        p.policy = Mock()
        p.lin_vel_command = p.ang_vel_command = p.stand_command = 0
        p.base_height_command = p.waist_dofs_command = 0

    def tick(self, value):
        self.p.policy.return_value = np.array([[0., value]])
        self.p.policy_action()
        return self.p.command_sender.send_command.call_args.args[0]

    def test_reject_without_enabling_gains_or_retrying(self):
        p = self.p
        for value in [100, -100, 101, -101, np.nan, np.inf, -np.inf]:
            p.handle_joystick_button("start")
            np.testing.assert_array_equal(self.tick(value), [0, 0])
            self.assertFalse(p.use_policy_action)
            self.assertEqual(p.command_sender.no_action, 1)
            self.tick(1)
            self.assertFalse(p.use_policy_action)
        p.handle_keyboard_button("]")
        np.testing.assert_allclose(self.tick(1), [0.2, 0.55])
        self.assertTrue(p.use_policy_action)
        self.assertEqual(p.command_sender.no_action, 0)
        self.assertEqual(p.command_sender.kp_level, 0.5)

    def test_keep_interpolation(self):
        p = self.p
        p._handle_init_state()
        p.init_count = 250
        p._handle_start_policy()
        np.testing.assert_allclose(self.tick(-100), [0.1, 0.15])
        self.assertTrue(p.get_ready_state)
        self.assertEqual(p.init_count, 251)
        self.assertEqual(p.command_sender.no_action, 0)

    def test_cancel_during_inference(self):
        p = self.p
        for cancel in [p._handle_stop_policy, p._handle_init_state]:
            p._handle_start_policy()
            p.prepare_obs_for_rl.side_effect = lambda state: cancel()
            self.tick(1)
            self.assertFalse(p.use_policy_action)
            p.prepare_obs_for_rl.side_effect = None
            self.tick(1)
            self.assertFalse(p.use_policy_action)


if __name__ == "__main__":
    unittest.main()
