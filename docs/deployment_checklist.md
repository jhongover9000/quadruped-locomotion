# Deployment checklist

Most failed first deployments are interface mismatches, not RL problems.

For the Astra SuperMimic policies, the step-by-step path is [deploy_supermimic_astra.md](deploy_supermimic_astra.md).

## Before the robot moves

- [ ] Policy passes sim2sim (`scripts/sim2sim.py`) in plain MuJoCo
  (tool: exit code 0 means no fall, no safety trip and the observation self-check passed)
- [ ] Joint order matches `joint_names` in the robot YAML
  (tool: `policy_spec.json` `joints.names` in the release is the order the robot code must use)
- [ ] Joint sign conventions and zero offsets verified with the alignment jig
- [ ] IMU frame matches the simulated base frame (check projected gravity while tilting by hand)
- [ ] Default pose, action scale, PD gains, and control rate match the training config
  (tool: read them from the release's `policy_spec.json`, never retype them)
- [ ] Observation normalization is baked into the exported policy
  (tool: `scripts/export_policy.py` always does, and verifies ONNX against PyTorch)
- [ ] Log one sim rollout and one hardware rollout; compare observation vectors element by element
  (sim side: `scripts/sim2sim.py --check-obs` already compares the deployment builder with the
  training env; the hardware side still needs logging in the team's interface)
- [ ] Safety layer active: joint/torque clamps, tilt cutoff, watchdog, e-stop in hand
  (tool: `deploy/safety.py` SafetyLayer in `deploy/policy_runner.py`; the hardware e-stop must
  still cut motor power on its own)

## Staged testing

1. Hanging in the harness (legs should make a walking motion in the air)
2. Standing
3. Walking on the gantry
4. Free walking, slow commands first

Log every hardware run to `data/hardware_logs/` and compare against sim to refine the
actuator model and randomization ranges.
