"""Five-bar inverse kinematics for a 40-second stair cycle.

Positions are measured relative to the current stair nose in the sagittal plane.
The torso remains inverted. All lengths are in metres and angles in radians.
"""
import numpy as np


def smooth(t, start, duration):
    u = np.clip((t-start)/duration, 0, 1)
    return u**3*(10-15*u+6*u*u)


def reference(sim, elapsed, riser, tread):
    parameters = sim.P['parameters']
    radius = parameters['wheel_radius']
    nose_distance = np.sqrt(radius**2-(radius-riser)**2)
    local_time = min(elapsed, 119.999) % 40
    lower_axle = np.array([-nose_distance, radius])
    hip_start = lower_axle + [0, -parameters['d_hang']]
    hip_raised = lower_axle + [0, -.06]
    hip_bias=getattr(sim,'stair_hip_bias',.03)
    hip_start[0]+=hip_bias
    hip_raised[0]+=hip_bias
    front_clearance = .002 if riser > .16 else .01
    hip_forward = np.array([tread-parameters['body_length']/2-front_clearance, radius-.06])
    hip_supported = np.array([hip_forward[0], riser+parameters['body_height']/2+.003])
    hip = hip_start + smooth(local_time, 1, 4)*(hip_raised-hip_start)
    hip += smooth(local_time, 5, 5)*(hip_forward-hip_raised)
    hip += smooth(local_time, getattr(sim,'support_lower_start',8), getattr(sim,'support_lower_duration',2))*(hip_supported-hip_forward)
    wheel_positions = []
    for side in range(2):
        fraction = smooth(local_time, 15+8*side, 6)
        angle = (1-fraction)*np.arctan2(radius-riser, -nose_distance)+fraction*np.pi/2
        wheel = np.array([radius*np.cos(angle), riser+radius*np.sin(angle)])
        wheel += smooth(local_time, 30, 3)*(np.array([tread-nose_distance, riser+radius])-np.array([radius*np.cos(np.pi/2), riser+radius*np.sin(np.pi/2)]))
        wheel_positions.append(wheel)
    hip_final = np.array([tread-nose_distance, riser+radius-parameters['d_hang']])
    hip_final[0]+=hip_bias
    hip += smooth(local_time, 33, 4)*(hip_final-hip_supported)
    joint_angles = np.concatenate([sim.fb.ik(hip-wheel) for wheel in wheel_positions])
    return joint_angles, wheel_positions
