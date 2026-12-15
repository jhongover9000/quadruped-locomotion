# Astra series-elastic actuator for training (8 Dec 2026)

`astra_sea_actuator.py` is a batched torch class, `AstraSEA`. It replaces the built-in position actuator for
the 12 joints: the moteus PD acts on the motor angle, and a spring, damper and backlash transmission drives the link. The motor
angle and speed are integrated states, so this cannot be a stateless `torque_fn(q, dq, q_target)`.

## Parameters

All parameters were fitted on Astra's drop tests; the docstring has the numbers. Per joint type (hip, thigh, knee):

| Parameter | Hip | Thigh | Knee |
|---|---|---|---|
| Spring k (N m/rad) | 107 | 429 | 249 |
| Damper c (N m s/rad) | 3.25 | 0.10 | 0.15 |
| Rotor inertia Jm (kg m²) | 0.039 | 0.013 | 0.037 |

- **Backlash:** 0.025 rad in total, on every joint.
- **Torque limits, applied only while motoring:**
  - torque-speed line 250 N m × (1 − |w| / 26.4 rad/s), from the 8S battery;
  - power limit 0.85 × (500, 500, 900) W;
  - hard cap 30 N m.
- **Link-side friction** stays in your MJCF `frictionloss`. This class adds no friction.

## Use in the env, at each physics step

```python
act = AstraSEA(num_envs, device="cuda")
act.reset(q_link, dq_link, env_ids)                 # at episode reset: motor = link
tau, q_motor, dq_motor = act.step(q_link, dq_link, q_target, kp, kd, dt)
qfrc_applied[:, joint_dofs] = tau                   # in place of the position actuator
# observation joint_pos / joint_vel <- q_motor, dq_motor   (the moteus encoder is on the motor side)
```

The action delay stays where you have it: it delays `q_target`. For domain randomization, use
`act.randomize(env_ids, 0.7, 1.3)` to scale k, c and Jm per env and joint. The fit comes from drops, not from a bench, so treat it as uncertain.
The PACE runs will refine Jm, damping and delay.

## Check

`test_sea.py` compares the class against a fully coupled numpy reference, integrated at 0.25 ms. The model is one link per joint type with leg-like inertia, a PACE-like chirp at the policy gains, and a 12 s run.

| Outer step | Link angle error, rms (hip / thigh / knee) | Max error | Peak transmission torque |
|---|---|---|---|
| reference | – | – | 9.3 / 6.3 / 3.1 N m |
| 1 ms | 0.09 / 0.12 / 0.17° | 1.4° | 9.5 / 6.4 / 3.1 N m |
| 2 ms | 0.19 / 0.28 / 0.30° | 1.7° | 9.8 / 6.3 / 3.0 N m |
| 5 ms | 0.52 / 0.74 / 0.75° | 2.2° | 10.6 / 6.0 / 2.4 N m |

The class is stable at your 5 ms step: it runs 1 ms internal substeps with the link held, then the simulator moves the link. It is more
accurate at 1–2 ms physics steps. If the cost allows, use dt 0.002 with decimation 10.
