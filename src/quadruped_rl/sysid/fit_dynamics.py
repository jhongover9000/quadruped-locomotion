"""Fits armature, joint friction, damping, and link-mass scale so simulated
swing trajectories match real ones (least squares or CMA-ES).

The actuator and joint part is implemented as PACE in sysid/pace.py (CMA-ES on in-air
excitation logs: armature, damping, friction, bias, delay); scripts/fit_pace.py runs it.
Link-mass scale is not fitted there (PACE keeps the kinematics and inertias of the model).

TODO(phase 6): link-mass scale."""
