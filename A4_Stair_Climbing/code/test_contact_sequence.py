"""Behavioral checks for support-before-lift and pause/resume semantics."""
import unittest
import numpy as np
import mujoco
from stair_sequence import StairSequence,V2Sim,initialize_stair_pose
from planner import reference

class ContactSequenceTests(unittest.TestCase):
    def setUp(self):
        self.sim=V2Sim(terrain='stairs_170_280')
        self.obs=initialize_stair_pose(self.sim,.17)
        self.controller=StairSequence(.17,.28,self.sim)

    def test_initial_pose_is_level_and_closed_chain(self):
        rotation=self.sim.data.xmat[self.sim.torso].reshape(3,3)
        self.assertAlmostEqual(rotation[2,2],-1.,places=8)
        wheel_positions=self.sim.data.xpos[self.sim.wheel_body]
        np.testing.assert_allclose(wheel_positions[:,0],1-np.sqrt(.3**2-.13**2),atol=1e-8)
        np.testing.assert_allclose(wheel_positions[:,2],.3,atol=1e-8)
        eq=np.asarray(self.sim.data.efc_type)==int(mujoco.mjtConstraint.mjCNSTR_EQUALITY)
        self.assertLess(np.max(abs(self.sim.data.efc_pos[eq])),1e-8)

    def test_support_is_required_before_first_lift(self):
        self.controller.clock=14.999
        self.obs['contacts']={'tire_L':50.,'tire_R':50.}
        self.controller.step(self.obs)
        self.assertLess(self.controller.clock,15)
        _,wheels=reference(self.sim,self.controller.clock,.17,.28)
        self.assertAlmostEqual(wheels[0][1],.3,places=8)
        self.obs['contacts']['lid_pad']=10.
        self.controller.step(self.obs)
        self.assertGreater(self.controller.clock,15)
        self.assertEqual(self.controller.gate_events[-1]['phase'],15)

    def test_pause_holds_reference_and_resume_advances(self):
        self.controller.clock=18.
        self.controller.next_gate=1
        self.controller.pause()
        for _ in range(10):
            joints,wheels,_=self.controller.step(self.obs)
            self.assertEqual(self.controller.clock,18.)
            self.assertTrue(np.all(abs(joints)<=18))
            self.assertTrue(np.all(abs(wheels)<=22))
        self.controller.resume()
        self.controller.step(self.obs)
        self.assertGreater(self.controller.clock,18.)

    def test_missing_support_times_out_without_starting_lift(self):
        self.controller.clock=14.999
        self.controller.blocked_seconds=4.999
        self.obs['contacts']={}
        self.controller.step(self.obs)
        self.assertIsNotNone(self.controller.failure)
        self.assertLess(self.controller.clock,15)

if __name__=='__main__':
    unittest.main()
