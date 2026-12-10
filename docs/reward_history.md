# Rewards, costs and setup across the Astra PPO phases

As of 2026-12-10, branch `ppo-tuning`. Written as slide material:
- the timeline;
- the seven lessons the reward and setup changes taught;
- a compact weight table;
- an appendix with every phase in detail.

Sources:
- Weights and settings: each run's resolved config (`outputs/ppo/*/<run>/config.yaml`), the config that actually trained. Re-resolving an old preset today gives different numbers, because the robot configs were corrected on 12-04 to 12-06.
- Outcomes: `docs/orchestration.md` and `docs/gpu_tasks.md`.
- R2b sideways-swing analysis: the training recordings (`<run>/recordings/model_*/rollout.npz`).

## The line at a glance

| Stage | Phases | Dates | What changed | Result |
|---|---|---|---|---|
| 1. Baseline | G1, G3 (A0, A1) | 11-18 to 11-20 | Go1-style rewards on flat ground, commands up to 1 m/s | Walks (0.97 m/s at 1.0) on near-straight legs, 23-28 mm foot clearance |
| 2. Gait shaping | D, E, F | 11-20 to 11-21 | D: foot_clearance +1, knee_bend, base_height_band, feet_slip. E: rated-torque cost. F: absolute action scale | D bends the knees, 72-80 mm clearance. E stops walking. F tracks but jitters |
| 3. Simplify | H, I | 11-21 | H drops foot_clearance. I adds torque_rate and feet_impact | H tracks best (0.94 m/s at 1.0, CoT 0.42). I is smoother but judged worse. H kept |
| 4. Rough terrain | H_rough, J, K, A6 | 11-21 to 12-03 | Terrain curriculum. J: gentler slopes, promotion needs a fall-free episode. K: heading commands for 70% of envs | J plateaus at ~1500 iterations. K's mean level 5.47 against J's 1.79. Releases v1 (K@1500), v2 (K@3000) |
| 5. Torque variants | L, M, N | 11-27 to 11-29 | L: rated-torque cost doubled. M: taller height band. N: stand_still | No variant gets the calf under its rating. L weaker on terrain, N seed 1 collapsed |
| 6. Team feedback reset | O_hw, O2, O3 | 12-06 to 12-08 | Team pose (stance3), commands up to 0.3 m/s, tracking width 0.25 to 0.05, soft ground, standing terms. O2: air-time target 0.5 to 0.25 s. O3: 3-foot support rule, or rigid ground | O_hw jitters with feet held up. O2 hops. O3_nohop diverges. O3_rigid trots cleanly with 1.8-3.3 cm swings |
| 7. Trot shaping | O4 (v4), O5 (v3), O6 | 12-08 to 12-09 | O4: five gait terms, ramped in. O5: taller stance4, knee rated at 5 N m, commands to 0.6 m/s. O6: knee_overbend, flat_orientation -2.5, feet_stumble | O4 first through rough and stairs, 7.4 cm swings, calf at 30 N m in 28% of stances. O5 front-crouched, calf at 30 N m in 62%. O6 collapses after ~2000 |
| 8. Measured robot | O4_v8soft, R1, R2, R2b | 12-09 to 12-10 | The team's measured robot (19 kg, rearward COM, PACE actuators, 0-40 ms delay). R: torque_budget above 22 N m, yaw tracking width 0.02, slowest walking command 0.1 m/s. R2b: penalties ramped from 0, dead-start stop | v8soft near the knee rating but too slow. R1 no better than O4. R2 dead at the start. R2b fails 8 team criteria and sweeps its legs sideways |

Phase P (a stance ablation in three steps on top of J) was specified but never trained.

## What the changes did

### 1. A reward for a gait feature gets met by the cheapest motion available

Three times a shaping term produced a gait nobody wanted:

- **foot_clearance (D, F):** long airborne diagonal pairs and stepping in place, about twice the cost of transport. Dropped in H.
- **feet_air_time (O_hw, O2):** with a 0.5 s target at slow commands, the robot jittered and held its feet up. With 0.25 s it hopped on two legs.
- **swing_height (from O4):** on the measured robot (R2b), the 8 cm target is met by rolling the hip outward instead of bending the knee. Each step sweeps the leg 20-40 deg sideways.

Lesson: give each shaping term a cost on the motion that would cheat it. Check gaits per joint as well as by return.

### 2. Torque costs fight tracking, and the knee has never come under its rating while walking well

- E's rated-torque cost (-0.015, ramped in over iterations 300-1000) stopped forward walking: 0.01 m/s at 0.5 and 1.0 commands. F fixed that with the action scale, not the cost.
- L doubled the cost. It was weaker on terrain and the calf stayed above its rating.
- O5 and O6 scored the knee against 5 N m instead of 13. O5's calf still hit 30 N m in 62% of stances, and O6 collapsed.
- R's torque budget (above 22 N m) left knee RMS at 24-30 N m (R1) and about 25 N m (R2b).
- Only O4_v8soft reached 13.4-14.0 N m, at 0.11 m/s for a 0.2 m/s command.

So far, the knee load has followed the stance pose and body mass more than any cost weight.

### 3. Clipping the reward at zero kills a cold start when penalties dominate

Every run clips the step reward at 0. Once the penalties outweigh the tracking reward, every step clips. PPO then gets no signal, and the entropy term inflates the action noise.

- **O3_nohop:** an unramped support penalty gave a return of 0, and action std rose from 1 to 48.
- **R2:** 100% of steps were clipped by iteration 10. The run died, with std 1 to 65.
- **What worked:**
  - ramps: O4's gait terms over iterations 100-500, and R2b's height-band and slip penalties from 0 over 0-200;
  - the zero-reward and dead-start stops.

The tight tracking widths since O_hw (0.05, and 0.02 for yaw in R) keep the tracking reward small until tracking is good. That leaves the penalties dominant early. This is an inference, not a measurement.

### 4. Iterations past about 1500 stopped helping

- J plateaued at ~1500: from 1500 to 3000, tracking rose 1%.
- O6 collapsed from ~2000. Clipped fraction went from 0.22 to 0.55, knee RMS from 9 to 25 N m, and it spun in place.
- R2b's return was flat from ~500 (15.5-16). Extending it to 3000 took the failed team criteria from 10 and 9 to 8 and 8.

Since O4_v8soft, a zero-reward stop ends runs that turn negative.

### 5. Commands and curriculum decide what gets learned

- K's heading commands fixed the curriculum stall (mean level 1.79 to 5.47) with no reward change.
- Since O_hw, forward commands stop at 0.3 m/s (0.6 m/s in O5 and O6).
- Slow commands come out slower still. O4 gives 0.08 m/s at 0.15 and 0.20 at 0.25. R2b gives 0.09-0.11 m/s at 0.2 in the team tour.
- Without fast commands, the policy never learns to get clearance from a long stride. The 8 cm swing height has to come from somewhere else (lesson 1).

### 6. The robot model changed outcomes as much as the rewards did

- **Soft ground (O_hw):** softness was drawn per foot and stuck to it, so the policy spared its "soft" leg. Rigid ground (O3_rigid) gave the first clean trot.
- **PACE knee armature (0.001):** the simulated knee became nearly massless, joint_acc cost 37x O4's, and the v8soft fine-tune failed. v8b uses 0.015.
- **Hip geometry:** the leg hangs 0.151 m outboard of the hip roll axis, the default hip roll is 0, and the torque cost rates the hip roll at 5 N m. Standing straight would put about 14 N m on it. R2b tucks the feet about 13 deg inward in stance (mean torque 3.5-4.7 N m) and rolls them out to lift them.

### 7. Stance changes moved the knee problem rather than solving it

- **stance2** (hip 0.2, thigh 0.65, calf -1.10): straight-legged shuffling until D's knee terms.
- **stance3** (the team's crouched pose): O4's calf at 30 N m in 28% of stances, and about 25 N m RMS on the measured robot.
- **stance4** (taller, O5): front-crouched, with the calf at 30 N m in 62% of stances.

Phase P was built to isolate the stance effect and never ran.

## Reward weights and key settings by stage

Blank cells mean the term is absent. All runs also keep track_lin_vel_xy 1, track_ang_vel_z 0.5, lin_vel_z -2, ang_vel_xy -0.05, joint_acc -2.5e-7, action_rate -0.01, joint_pos_limits -10, feet_air_time 1 and undesired_contacts -1.

| Term or setting | G1/G3 | D | E | F | H | J, K | O_hw | O2 / O3_rigid | O4 (v4) | O5 (v3) | O6 | R1, R2, R2b |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| torques | -2e-4 | -2e-4 | | | | | | | | | | |
| flat_orientation | -0.5 | -0.5 | -0.5 | -0.5 | -0.5 | -0.2 | -0.2 | -0.2 | -0.2 | -0.2 | -2.5 | -0.2 |
| foot_clearance | | 1 | 1 | 1 | | | | | | | | |
| feet_slip | | -2 | -2 | -2 | -2 | -2 | -2 | -2 | -2 | -2 | -2 | -2 |
| knee_bend | | -0.3 | -0.3 | -0.3 | -0.3 | -0.3 | -0.3 | -0.3 | -0.3 | -0.3 | -0.3 | -0.3 |
| base_height_band | | -100 | -100 | -100 | -100 | -100 | -100 | -100 | -100 | -100 | -100 | -100 |
| torques_rated | | | -0.015 | -0.015 | -0.015 | -0.015 | -0.015 | -0.015 | -0.015 | -0.015 | -0.015 | -0.015 |
| torque_rate | | | | | | | | -0.01 | -0.01 | -0.01 | -0.01 | -0.01 |
| feet_impact | | | | | | | | -2 | -2 | -2 | -2 | -2 |
| stand_still | | | | | | | -0.5 | -0.5 | -0.5 | -0.5 | -0.5 | -0.5 |
| stand_feet_load | | | | | | | 0.5 | 0.5 | 0.5 | 0.5 | 0.5 | 0.5 |
| low_support | | | | | | | | | -1 | -1 | -1 | -1 |
| gait_sync | | | | | | | | | 1 | 1 | 1 | 1 |
| air_time_variance | | | | | | | | | -1 | -1 | -1 | -1 |
| long_swing | | | | | | | | | -1 | -1 | -1 | -1 |
| swing_height (8 cm) | | | | | | | | | -2 | -2 | -2 | -2 |
| knee_overbend | | | | | | | | | | | -0.5 | |
| feet_stumble | | | | | | | | | | | -0.5 | |
| torque_budget (22 N m) | | | | | | | | | | | | -0.5 |
| Torque rating used (hip, thigh, knee, N m) | | | 5, 5, 5 | 5, 5, 5 | 5, 5, 5 | 5, 5, 5 | 5, 5, 13 | 5, 5, 13 | 5, 5, 13 | 5, 5, 5 | 5, 5, 5 | 5, 5, 13 |
| air_time_target (s) | 0.5 | 0.5 | 0.5 | 0.5 | 0.5 | 0.5 | 0.5 | 0.25 | 0.25 | 0.25 | 0.25 | 0.25 |
| tracking width (lin / yaw) | 0.25 | 0.25 | 0.25 | 0.25 | 0.25 | 0.25 | 0.05 | 0.05 | 0.05 | 0.05 | 0.05 | 0.05 / 0.02 |
| Forward commands (m/s) | -1 to 1 | -1 to 1 | -1 to 1 | -1 to 1 | -1 to 1 | -1 to 1 | -0.2 to 0.3 | -0.2 to 0.3 | -0.2 to 0.3 | -0.3 to 0.6 | -0.3 to 0.6 (half slow) | -0.2 to 0.3, min 0.1 |
| Heading commands | | | | | | K: 70% | 70% | 70% | 70% | 70% | 70% | 30% |
| Robot / stance | astra, stance2 | stance2 | stance2 | stance2 | stance2 | stance2 | stance3 | stance3 | stance3 | stance4 | stance4 | stance3_v8b (measured) |
| Ground | rigid | rigid | rigid | rigid | rigid | rigid | soft, per foot | soft / rigid | rigid | rigid | rigid | soft |
| Terrain | flat | flat | flat | flat | flat | rough | rough | rough | rough | rough | rough | rough |

The torque rating row is what torques_rated divides by. Ramps:
- torques_rated is ramped in over iterations 300-1000 from E on;
- the O2 and O4 terms over iterations 100-500;
- R2b's base_height_band and feet_slip over iterations 0-200.

## Appendix: phase by phase

Compiled on 12-10 from the run configs, with `quadruped_rl.utils.config.load_preset` for presets that never trained (marked "resolved"). "O:" line numbers point into docs/orchestration.md as it stood that day, and "G" means docs/gpu_tasks.md. One PPO iteration is 24 env steps.

### Lineage (parent = `inherit:`)

```
(astra plain, flat_velocity, no preset: G1, G3 a/b/c baselines)
astra_D -> astra_E -> astra_F -> astra_G (F on rough, never run)
                          \-> astra_H -> astra_H_rough -> astra_J_rough -> astra_K_heading -> astra_O_hw (stance3 robot)
                                  \-> astra_I -> astra_I_rough (never run)         |  \-> astra_K_amp (AMP, not run)
                                       astra_J_rough -> L_torque, M_tall, N_stand  |
                                       astra_J_rough -> P1_stance -> P2_robot -> P3_slow (never run)
astra_O_hw -> O2_uniform -> O2_step
                         -> O3_nohop
                         -> O3_rigid -> O4_trot -> O4_v8soft -> R1_ft -> R2_scratch -> R2b_scratch -> (R2b_ext = same preset, resumed)
                                              \-> O5_tall -> O6_posture
```
Note: L, M, N inherit J, not K. K released: v1 = K s1 @1500, v2 = K_3000 s1; v3 = O5 (released by the user), v4 = O4 (O:208-228, 426-437).

### Per-phase notes

Convention: "x: old -> new" against the parent. Defaults unchanged are not repeated. All PPO runs: 4096 envs, 24 steps/env, lr 1e-3 adaptive (KL 0.01), actor/critic 512-256-128 ELU, `clip_reward_at_zero: true`, physics_dt 0.005, decimation 4 (50 Hz), episode 20 s, action = default + 0.25*a.

#### Baselines A0/A1 (no preset): G1 and G3
- Source: `outputs/ppo/flat_velocity/20261118_132425_astra_s0` (G1), `..._214344_astra_stance2_s0` (G3 b), `..._224636_astra_stance2_s0` (G3 c, `--set rewards.torques=-1.0e-3`). Dates 11-18 to 11-20. Spec: none (gpu_tasks G1, G3).
- Rewards (flat_velocity defaults, Go1-derived): track_lin_vel_xy 1, track_ang_vel_z 0.5, lin_vel_z -2, ang_vel_xy -0.05, flat_orientation -0.5, torques -2e-4, joint_acc -2.5e-7, action_rate -0.01, joint_pos_limits -10, feet_air_time 1 (target 0.5 s), undesired_contacts -1. tracking_sigma 0.25. G3c: torques -1e-3 (5x).
- Setup: 1500 it. flat terrain. Commands vx +-1, vy +-0.5, wz +-1, standing 0.1, resample 10 s, no heading. action scale_mode effort_relative (0.094 rad per unit at the knee). Robot `astra` (17 kg, stance hip 0/thigh 0.785/calf -1.571, ideal_pd, armature 0) -> G3 b/c `astra_stance2` (hip 0.2, thigh 0.65, calf -1.10, trunk 0.48 m); DR: friction 0.3-1.5, mass -1.36..+2.72 kg, COM +-35 mm, kp/kd +-10%, motor_strength 0.9-1.1, delay 0-1 steps (0-20 ms), pushes.
- Outcome: G1 "walks: 0.97 m/s when commanded 1.0 m/s, no falls; return 21.5" (G, G1). G3: "All three trot, track well and never fall ... converge on near-straight legs: calf 0.3-0.6 rad straighter than default, trunk 0.49-0.53 m, knee swing 0.24-0.39 rad, median foot clearance 23-28 mm" (O:809-820). C (stance2 + torques 5x) lowest power 34 W at 1 m/s.

#### D: astra_D (parent: baseline astra_stance2; 11-20/21; spec: comments in preset + gpu_tasks G4)
- Rewards added: foot_clearance 0 -> 1.0 (reward_params foot_clearance_target 0.07 m, std 0.05 -> 0.01, tanh_mult 2.0); feet_slip 0 -> -2.0; knee_bend 0 -> -0.3 (knee_min_bend 0.9 rad); base_height_band 0 -> -100 (band [0.43, 0.47] m). torques -2e-4 kept. Weights calibrated on the shuffling G3 rollout (each penalty ~0.1-0.3/step vs ~1.3 tracking).
- Curriculum: none, flat, 1500 it, no resume. Commands unchanged. Robot: astra_stance2 with torque-speed curve (24 V, 0.1 ohm assumed), knee friction DR, armature 0.015 +-50% (G, G4).
- Outcome: "D: knees bent (calf -1.25), trunk 0.46 m, clearance 72-80 mm; smooth; one fall walking backward; knee RMS 9.5-11.5 N m, 85 W at 1 m/s, CoT 0.70" (O:839-842).

#### E: astra_E (parent D; 11-20/21)
- torques -2e-4 -> 0 (removed); torques_rated 0 -> -0.015 (sum (tau/continuous_torque)^2). Ramp torques_rated: 0x at 7200 steps -> 1x at 24000 (iteration 300-1000). First use of `reward_ramps`.
- Outcome: "E: FAILED. It ignores forward commands (0.01 m/s when commanded 0.5 and 1.0) ... the rated-torque penalty at -0.015, on top of the knee bend floor, outweighs forward tracking" (O:843-845).

#### F: astra_F (parent E)
- Reward weights unchanged; action.scale_mode effort_relative -> absolute (0.25 rad on every joint; knee was 0.094 rad/unit). So action_rate penalty is ~2.7x weaker in joint terms at the knee.
- Outcome: "tracks everything, no falls; knee RMS 8.6-10.6 (lowest of walking runs) but jittery (jerk 3.8e8, HF torque 0.26), steps in place when told to stand, 95 W at 1 m/s" (O:846-851). Picked for rough terrain (astra_G, never run); then replaced by H after the user saw two-feet-down high steps (O:857-859).

#### H: astra_H (parent F; 11-21, seed 9070)
- foot_clearance 1.0 -> 0 (removed). Everything else F. Reason: swing-height reward gave long ~75-80 mm airborne diagonal pairs, stepping in place, twice the cost of transport.
- Outcome: "best tracking of any Astra run (0.44 m/s at 0.5, 0.94 at 1.0), no falls; clearance 26-44 mm; 66 W at 1 m/s; CoT 0.42" (O:874-877).

#### I: astra_I (parent H; 11-21, seed 9070)
- Added torque_rate 0 -> -0.02 (ramp 0.25x @2400 -> 1x @12000 = iteration 100-500); feet_impact 0 -> -2.0 with impact_force_k 3.0 (foot load above 0.75 body weight). Reason: F's jitter.
- Outcome: "smoother at the joints (jerk 4.0e7, HF 0.08) and cheaper (53 W, CoT 0.36) but knee stiffens, trunk rocks more, taps feet when standing (3.7 switches/s vs 0.4); judged more jittery to look at" (O:878-885). Pick: H (G5). (torque_rate/feet_impact come back in O2.)

#### H_rough: astra_H_rough (parent H; 11-21; spec: preset header)
- Rewards: flat_orientation -0.5 -> -0.2 (from rough_velocity.yaml). Terrain: flat -> curriculum, 10 levels, 8 m tiles, max_init_level 5, sub-terrains flat .2, stairs .2, stairs_inv .2, slope .1 and slope_inv .1 (range 0-1.0 rise/run, up to 45 deg), random_rough .1, wave .1. bad_orientation termination removed (1.0 -> null). Critic gets height_scan. 1500 it. stance2 robot.
- Outcome: "terrain level fell 2.51 -> 1.79 over 1500 iterations; only hf_pyramid_slope climbed; 45 deg slopes with friction down to 0.3; mjlab promotes on distance even when the episode ends in a fall" (O:1097-1103, Log 11-21).

#### J: astra_J_rough (parent H_rough; 11-22; spec: preset header, Log 11-21)
- Rewards unchanged (isolates terrain). Terrain: flat .2 -> .1; slopes .1 -> .2 each with slope_range [0,1.0] -> [0,0.6] (<= ~31 deg); stairs .2 -> .15 each. curriculum.promote_requires_timeout false -> true (must finish the episode without a fall to be promoted). max_iterations 1500 -> 3000 (3 seeds: s0 11-22, s1/s2 11-25).
- Outcome: "Base-contact resets 0.077 -> 0.019; base_height penalty -0.50 -> -0.10; plateau ~1500 iterations (tracking +1%, level +0.06 from 1500 to 3000). Gauntlet 16, 16, 15 of 16; beacon 100% (median 26.1-26.4 s)" (O:412-416, 1110-1112, 1118-1126).

#### K: astra_K_heading (parent J; 11-27; spec: docs/specs/a4_variants.md)
- commands.heading_fraction 0 -> 0.7 (heading_stiffness 1.0): 70% of envs steer wz to a sampled heading. max_iterations 3000 -> 1500. No reward change. Reason: curriculum stall (flat tiles at level 1.68), random wz gave ~1 m arcs that never reach the 4 m promotion distance.
- Outcome: "mean level 5.47 (J 1.79), flat tiles 5.69 (J 1.90), tracking reward 0.84 (J 0.88)" (Log 11-27, O:1132-1138). A4 pick: "K is the only preset where both seeds finish the directions course (16/16 each); ladder sums 26 and 28 against J's 26 and 17 at 1500" (O:1151-1157). Release v1 = K s1 @1500.
- **A6 (K_heading_3000, run `astra_K_heading_3000_s{0,1}`, 12-02/03; spec a4_variants/A6 queue):** same config, max_iterations 1500 -> 3000, resumed from the 1500 checkpoint (terrain level restarts: ~2.5 at iteration 1501, back to 5.5). Outcome: "3000 equal to or better than 1500 for both seeds; v2 = K_3000 s1; directions 16/16, 0 falls for all four policies; s0 base-contact 0.093 -> 0.065, return 12.0 -> 13.1" (O:436-438, 1158-1166). Resume source is inferred from the Log text, not from a recorded flag.

#### L, M, N: astra_L_torque / astra_M_tall / astra_N_stand (parent J, not K; A4, presets 11-27/29; spec a4_variants.md)
- L: torques_rated -0.015 -> -0.03. M: base_height_band [0.43,0.47] -> [0.46,0.50]. N: stand_still 0 -> -0.5 (new term; sum |q - q_default| while command ~0). All 1500 it, no heading. Reason: knee RMS 7.6-10 N m vs 5 N m rating.
- Outcome: "No A4 variant got the calf under the 5 N m rating; K is 7.3-7.6 N m RMS standing, 11.4-11.9 at 1.0 m/s" (O:457-459). "L is weaker on terrain, M has one weak seed, N s1 collapsed (falls at spawn, every joint at the 30 N m clip; cause not found)" (Log 12-02, O:1151-1157).

#### O_hw: astra_O_hw (parent K; 12-06; spec: preset header + O:289-381 "Hardware feedback retrain")
- Why: team's v1 hardware test (stood on hard floor, fell on foam, stance unreachable, walks only from ~0.4 m/s).
- Rewards: stand_still 0 -> -0.5 and stand_feet_load 0 -> 0.5 (new: mean foot load fraction while standing). reward_params: tracking_sigma 0.25 -> 0.05; min_command 0.1 -> 0.03 (stand/moving threshold for stand_still, feet_air_time, foot_clearance); base_height_band [0.43,0.47] -> [0.4157,0.4507] (nominal 0.4357 -0.02/+0.015). air_time_target stays 0.5.
- Curriculum: promote_rule distance -> commanded_path (promote if timed out, commanded path L >= 1 m and distance >= 0.5 L; demote on fall or distance < 0.25 L). max_iterations 1500 -> 3000.
- Commands: vx [-1,1] -> [-0.2,0.3]; vy [-0.5,0.5] -> [-0.15,0.15]; wz [-1,1] -> [-0.5,0.5]; standing 0.1 -> 0.2; resample 10 -> 5 s; command ramp ramp_lin_acc 0.4 m/s^2, ramp_ang_acc 1.0 rad/s^2 (new); heading 0.7 kept.
- Robot astra_stance2 -> astra_stance3: default pose hip 0.2 -> 0, thigh 0.65 -> 0.7679, calf -1.10 -> -1.2566 (nominal height 0.4808 -> 0.4357 m; feet 452 mm apart). Actuator (team corrections): continuous_torque [5,5,5] -> [5,5,13], no_load_speed 22.6 -> 26.4, power cap [500,500,900] W, efficiency 0.85, frictionloss [0.2,0.2,2] -> [0.5,0.2,2.0]. DR: knee friction absolute 1.5-3.5 N m (frictionloss_scale removed), kp_scale [0.9,1.1] -> [0.75,1.1], motor_strength [0.9,1.1] -> [0.9,1.0], friction [0.3,1.5] -> [0.3,1.0], encoder_bias 0.015 -> 0.02, IMU attitude bias +-2 deg, reset drop 2-5 cm, reset_joint_pos 0.3, **ground softness** foot solref timeconst 0.01-0.08 s (log-uniform), dampratio 0.8-2.0, per-foot scale 0.75-1.33.
- Outcome: "finished 3000 iterations with no falls, but jittered and kept feet off the ground (user video)"; causes: feet_air_time (t_air - 0.5) per touchdown made slow short steps negative; per-foot softness sticks to the foot (O:277-288).

#### O2_uniform / O2_step (parent O_hw / O2_uniform; 12-07; spec: preset headers, O:266-288)
- O2_uniform vs O_hw: torque_rate 0 -> -0.01 (ramp 0.25x@2400 -> 1x@12000) and feet_impact 0 -> -2.0 (impact_force_k 1.5 -> 3.0); air_time_target 0.5 -> 0.25 s; new reward_params.air_time_min_command 0.1 (feet_air_time gated at 0.1 while min_command stays 0.03). Robot: foot_solref_foot_scale [0.75,1.33] -> [1,1] (one softness per episode for all feet). max_iterations 3000 -> 1500. Commands unchanged.
- O2_step vs O2_uniform: foot_solref_foot_scale back to [0.75,1.33] with foot_solref_resample: step (airborne foot's softness redrawn each step), robot `astra_stance3_stepsoft`. No reward change.
- Outcome: "hop at 0.1-0.3 m/s (two legs up, jump). Dropped." (O:212). In sim2sim O2_uniform stands on FL+RR alone 67% of the time, flight 5% (preset O3_nohop header).

#### O3_nohop (parent O2_uniform; 12-08; spec docs/specs/o3_hopping.md)
- low_support 0 -> -0.5 with support_min_feet 3 (every moving step with < 3 feet down costs; NOT ramped); air_time_max_bonus (none) -> 0.0 (touchdown pays at most 0: short steps cost, long swings do not pay).
- Outcome: "diverged: unramped fewer-than-3-feet penalty pushed every step below 0, clip_reward_at_zero gave return 0, action std 1 -> 48" (O:213-216); run stopped at iteration 800 (status.json finished=false).

#### O3_rigid (parent O2_uniform; 12-08; spec o3_hopping.md)
- No reward change. Robot astra_stance3_rigid: foot_solref timeconst/dampratio/scale removed (rigid ground as in K/v1 training).
- Outcome: "clean trot, no hopping, but 1.8-3.3 cm swings; stuck at the rough-to-stairs edge" (O:214-216). Becomes the base of O4/O5.

#### O4_trot (parent O3_rigid; 12-08; spec docs/specs/o4_trot.md) -> release v4
- Rewards added: gait_sync 0 -> +1.0 (diagonal-pair timing, std 0.1, max err 0.2); air_time_variance -> -1.0 (cap 0.5); long_swing -> -1.0 (max air 0.5 s); low_support -> -1.0 (support_min_feet 2: flight phases only; was a 3-foot rule in O3_nohop); swing_height -> -2.0 (target 0.08 m peak). air_time_max_bonus = 0.0 (capped). Each of these five RAMPED 0.25x @2400 -> 1x @12000 (iteration 100-500), the fix for O3_nohop's divergence. max_iterations 1500. No command/robot change vs O3_rigid.
- Outcome: "first O through rough, stairs and the 20 deg incline (1 fall); ladders stairs 2 (6 cm), curb 1, blocks 3; slow tour 0.15 -> 0.08, 0.25 -> 0.20 m/s, 7.4 cm swings, 0 falls; calf hits 30 N m in 28% of stances (J 8%), walks crouched (calf -1.34)" (O:217-223). Released as v4.

#### O5_tall (parent O4; 12-08; spec docs/specs/o5_tall.md) -> release v3
- Rewards unchanged except torques_rated_ref [5,5,5] (null -> keep the 5 N m divisor on the calf; the stance3 calf rating of 13 N m had made the knee penalty ~7x weaker). base_height_band [0.4157,0.4507] -> [0.4392,0.4742].
- Commands: vx [-0.2,0.3] -> [-0.3,0.6]; vy +-0.15 -> +-0.25; wz +-0.5 -> +-0.8. save_interval 100 -> 50.
- Robot astra_stance3 -> astra_stance4: pose hip 0, thigh 0.65, calf -1.10; nominal height 0.4592 m. DR unchanged.
- Outcome: "gauntlet 15/16 finished at 0.5-0.7 m/s (K 16/16), but front-crouched (front calf -1.66, nose down 7 deg), calf at 30 N m in 62% of stances, worse than O4 at 0.25 m/s on stairs/curb/blocks" (O:224-228).

#### O6_posture (parent O5; 12-09; spec docs/specs/o6_posture.md)
- Rewards: knee_overbend 0 -> -0.5 (knee_max_bend 1.35 rad, stance legs only); flat_orientation -0.2 -> -2.5; feet_stumble 0 -> -0.5; both new terms ramped 0.25x @2400 -> 1x @12000. max_iterations 3000 (trained to 4400).
- Commands: slow_fraction 0 -> 0.5 with slow_ranges vx [-0.2,0.3], vy +-0.15, wz +-0.5 (team's ranges); the rest as O5.
- Outcome: "model_1500 tracks 0.25-1.0 m/s, 0 falls, but freezes for minutes on stairs and 20 deg decline at 0.25 m/s. From ~2000 it collapses: clipped fraction 0.22 -> 0.55, action std up, knee RMS 9 -> 25 N m, spins at ~-2 rad/s" (O:229-235). Lesson: 1500 it. is the limit for O-style runs; watch Train/clipped_fraction.

#### Phase P: P1_stance / P2_robot / P3_slow (parent J chain; 12-09; spec docs/specs/p_stance_ablation.md) -- NEVER TRAINED
- Purpose: add the team's requests back onto J in three groups, to isolate which breaks things. All "resolved" numbers (no runs).
- P1 vs J: robot astra_stance4_j = J's robot exactly (old actuator/DR) with astra_stance4 pose (hip 0.2 -> 0, nominal 0.4808 -> 0.4592); base_height_band [0.43,0.47] -> [0.4084,0.4484]; max_iterations 3000 -> 1500; save_interval 50. Rewards identical to J.
- P2 vs P1: robot astra_stance4 = team model + DR (continuous_torque [5,5,13], power cap, frictionloss_range knee 1.5-3.5, kp_scale, motor_strength, IMU bias, reset drop, reset_joint_pos, friction [0.3,1.0], rigid ground); torques_rated_ref [5,5,5].
- P3 vs P2: tracking_sigma 0.25 -> 0.05; min_command 0.1 -> 0.03; air_time_min_command 0.1; stand_still -0.5, stand_feet_load 0.5; standing_fraction 0.1 -> 0.2; slow_fraction 0 -> 0.5 (O_hw ranges). (No gait terms, no ground softness, heading 0, promote_rule distance.)
- Outcome: **none recorded.** O:258-262 says only "Queue scripts/dev/queue_phaseP.py (dry run OK)". No `outputs/ppo/*P*` runs exist.

#### O4_v8soft: astra_O4_v8soft (parent O4; 12-09; spec docs/specs/o4_soft_finetune.md rev 2)
- Rewards/commands unchanged (O4's). Resume source: O4 `model_1500.pt` (`--resume`, +1500 iterations, run config records end 3000; ramps already past their end since step counter restarts at 36000; terrain levels restart). New `algo.clipped_stop` {threshold 0.35, window 50, after 300}: stop when 50-iteration mean of clipped_fraction (steps with total reward clipped to 0) > 0.35. save_interval 50.
- Robot astra_stance3 -> astra_stance3_v8 (the team's measured robot): mass 17.0 -> 19.05 kg (trunk_mass_add 2.05, trunk_com_dx -0.06 => whole-body COM x ~ -41 mm); actuator armature [0.015]*3 -> [0.014,0.012,0.001] (PACE fit), frictionloss [0.5,0.2,2.0] -> [0.75,0.42,2.5], viscous damping [0.1,0.14,0]; DR: mass +-1.905 kg, COM x +-66 mm, friction [0.3,1.0] -> [0.3,2.5], kp_scale [0.85,1.1], kd_scale [0.85,1.15], armature_scale [0.7,1.4], delay action_delay_steps [0,1] -> action_delay_substeps [0,8] (0-40 ms), **soft ground back on** (timeconst 0.01-0.08, dampratio 0.8-2.0, uniform).
- Outcome: stopped at 2050 by the new rule ("clipped_fraction 0.377 > 0.35", status.json). Floor comparison of O4_v8soft@2050 "FAILs vx at 0.2, yaw drift (15-20 deg), walking pitch (7.8 deg), knee RMS (13.4-14.0 N m), knee > 27 N m (180-295 ms)" (O:196-199). R1 preset header gives the cause: joint_acc -1.91 vs -0.05 for O4, because PACE knee armature 0.001 makes the sim knee nearly massless. Unfine-tuned O4 on this robot: 0.25 m/s command gives -0.02/0.05/0.13 m/s at 0/20/40 ms delay (O:250-254).

#### R1_ft: astra_R1_ft (parent O4_v8soft; 12-09; spec docs/specs/r_team_retrain.md)
- Rewards: torque_budget 0 -> -0.5 (budget 22 N m, sum (max(0,|tau|-22)/22)^2), ramped 0x @7200 -> 1x @24000 (iteration 300-1000; a resume starts past the end). reward_params: ang_tracking_sigma null -> 0.02 (yaw drift costs; lin tracking_sigma stays 0.05).
- Commands: min_moving_speed 0 -> 0.1 (a non-standing command is scaled up to 0.1 m/s so standing never wins); heading_fraction 0.7 -> 0.3. vx/vy/wz and standing 0.2 unchanged.
- Robot astra_stance3_v8 -> v8b: knee armature 0.001 -> 0.015 (team: their series-elastic knee), friction DR [0.3,2.5] -> [0.3,1.2], mass DR +-1.905 -> [-1.05,+1.45] kg (18-20.5 kg), COM x DR [-66,66] -> [-45,66] mm.
- Resume: **O4 `model_1500.pt`** (not v8soft's checkpoint), +1500 iterations to 3000; clipped_stop {0.35, 50, 300} inherited; save_interval 50.
- Outcome: "no checkpoint passes the team's criteria, none beats O4@1500. Worst failures: knee RMS 24-30 N m (limit 13), knee > 27 N m for 1.7-3.1 s (limit 100 ms), walking pitch 10-13 deg (limit 4), yaw drift 13-51 deg (limit 10). Best model_2500 with 7 failing criteria. Torque budget did not bring knee RMS down." (O:116-122).

#### R2_scratch: astra_R2_scratch (parent R1_ft; 12-09)
- Same task and robot as R1, trained from scratch (no resume), max_iterations 3000 -> 1500; clipped_stop.after 300 -> 600.
- Outcome: "dead: zero-reward stop fired at 600, return 0.000 from iteration ~100, action std 1 -> 65, action_rate -339. clipped_fraction reached 1.00 by iteration 10 (O4: 0.96, then falling), base_height_band and feet_slip ~2x O4's" (O:123-135).

#### R2b_scratch: astra_R2b_scratch (parent R2; 12-09/10; spec docs/specs/r2b_cold_start.md)
- Rewards weights unchanged, but base_height_band and feet_slip now ramped 0x @0 -> 1x @4800 steps (iteration 0-200) so a cold start is not 100% clipped. clipped_stop adds dead-start rule dead_threshold 0.98, dead_after 100 (stop if the 50-iteration mean clipped fraction >= 0.98 after 100 iterations). From scratch, 1500 iterations.
- Outcome: "cold start fixed: iteration 50 return 1.47, std 0.80, clip 0.82 (O4 1.469/0.82/0.73). Largest 50-it clip mean after iteration 100 was 0.68; after 600, 0.27. Flat since ~iteration 500: return 15.5-16, terrain level 5.0, error_vel_xy 0.54; R1@3000 had 16.8/3.1/0.50" (O:150-158).

#### R2b_ext (same preset as R2b, resumed; 12-10; spec docs/specs/r2b_videos_ext.md)
- Not a separate preset: `--preset astra_R2b_scratch --resume .../astra_R2b_scratch/checkpoints/model_1500.pt --max-iterations 1500` into `astra_R2b_ext`; run config max_iterations 1500 -> 3000, otherwise identical (ramps at full weight since the step counter is restored).
- Outcome: "No checkpoint passes the team's criteria. @3000 fails 8 (vx at 0.2 gives 0.09-0.11, yaw drift 12-17 deg, pitch 9-10 deg, knee RMS 25 N m); @2250 and @2750 fail fewest (6-7). Video: legs swing out sideways; cause: leg hangs 0.151 m outboard of hip roll axis, no reward term covers hip roll or swing-foot lateral position" (O:168-199).


### Weights and settings per phase (from resolved run configs)

Column key: G1/G3 base = plain astra baseline (G3 c used torques -1e-3); K = astra_K_heading (A6 K_3000 identical, 3000 it.). O4_v8soft, R1, R2b_ext values are the run config (resume end 3000). P1-P3 = resolved only.

#### Reward weights (blank = absent or 0)

| term | G1/G3 base | D | E | F | H | I | H_rough | J | K | L | M | N | O_hw | O2_uni | O2_step | O3_nohop | O3_rigid | O4 | O4_v8soft | O5 | O6 | P1 | P2 | P3 | R1 | R2 | R2b | R2b_ext |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| track_lin_vel_xy | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 |
| track_ang_vel_z | 0.5 | 0.5 | 0.5 | 0.5 | 0.5 | 0.5 | 0.5 | 0.5 | 0.5 | 0.5 | 0.5 | 0.5 | 0.5 | 0.5 | 0.5 | 0.5 | 0.5 | 0.5 | 0.5 | 0.5 | 0.5 | 0.5 | 0.5 | 0.5 | 0.5 | 0.5 | 0.5 | 0.5 |
| lin_vel_z | -2 | -2 | -2 | -2 | -2 | -2 | -2 | -2 | -2 | -2 | -2 | -2 | -2 | -2 | -2 | -2 | -2 | -2 | -2 | -2 | -2 | -2 | -2 | -2 | -2 | -2 | -2 | -2 |
| ang_vel_xy | -0.05 | -0.05 | -0.05 | -0.05 | -0.05 | -0.05 | -0.05 | -0.05 | -0.05 | -0.05 | -0.05 | -0.05 | -0.05 | -0.05 | -0.05 | -0.05 | -0.05 | -0.05 | -0.05 | -0.05 | -0.05 | -0.05 | -0.05 | -0.05 | -0.05 | -0.05 | -0.05 | -0.05 |
| flat_orientation | -0.5 | -0.5 | -0.5 | -0.5 | -0.5 | -0.5 | -0.2 | -0.2 | -0.2 | -0.2 | -0.2 | -0.2 | -0.2 | -0.2 | -0.2 | -0.2 | -0.2 | -0.2 | -0.2 | -0.2 | -2.5 | -0.2 | -0.2 | -0.2 | -0.2 | -0.2 | -0.2 | -0.2 |
| torques | -0.0002 | -0.0002 |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |
| joint_acc | -2.5e-07 | -2.5e-07 | -2.5e-07 | -2.5e-07 | -2.5e-07 | -2.5e-07 | -2.5e-07 | -2.5e-07 | -2.5e-07 | -2.5e-07 | -2.5e-07 | -2.5e-07 | -2.5e-07 | -2.5e-07 | -2.5e-07 | -2.5e-07 | -2.5e-07 | -2.5e-07 | -2.5e-07 | -2.5e-07 | -2.5e-07 | -2.5e-07 | -2.5e-07 | -2.5e-07 | -2.5e-07 | -2.5e-07 | -2.5e-07 | -2.5e-07 |
| action_rate | -0.01 | -0.01 | -0.01 | -0.01 | -0.01 | -0.01 | -0.01 | -0.01 | -0.01 | -0.01 | -0.01 | -0.01 | -0.01 | -0.01 | -0.01 | -0.01 | -0.01 | -0.01 | -0.01 | -0.01 | -0.01 | -0.01 | -0.01 | -0.01 | -0.01 | -0.01 | -0.01 | -0.01 |
| joint_pos_limits | -10 | -10 | -10 | -10 | -10 | -10 | -10 | -10 | -10 | -10 | -10 | -10 | -10 | -10 | -10 | -10 | -10 | -10 | -10 | -10 | -10 | -10 | -10 | -10 | -10 | -10 | -10 | -10 |
| feet_air_time | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 |
| undesired_contacts | -1 | -1 | -1 | -1 | -1 | -1 | -1 | -1 | -1 | -1 | -1 | -1 | -1 | -1 | -1 | -1 | -1 | -1 | -1 | -1 | -1 | -1 | -1 | -1 | -1 | -1 | -1 | -1 |
| base_height |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |
| foot_clearance |  | 1 | 1 | 1 |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |
| feet_slip |  | -2 | -2 | -2 | -2 | -2 | -2 | -2 | -2 | -2 | -2 | -2 | -2 | -2 | -2 | -2 | -2 | -2 | -2 | -2 | -2 | -2 | -2 | -2 | -2 | -2 | -2 | -2 |
| feet_stumble |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  | -0.5 |  |  |  |  |  |  |  |
| base_height_band |  | -100 | -100 | -100 | -100 | -100 | -100 | -100 | -100 | -100 | -100 | -100 | -100 | -100 | -100 | -100 | -100 | -100 | -100 | -100 | -100 | -100 | -100 | -100 | -100 | -100 | -100 | -100 |
| knee_bend |  | -0.3 | -0.3 | -0.3 | -0.3 | -0.3 | -0.3 | -0.3 | -0.3 | -0.3 | -0.3 | -0.3 | -0.3 | -0.3 | -0.3 | -0.3 | -0.3 | -0.3 | -0.3 | -0.3 | -0.3 | -0.3 | -0.3 | -0.3 | -0.3 | -0.3 | -0.3 | -0.3 |
| torques_rated |  |  | -0.015 | -0.015 | -0.015 | -0.015 | -0.015 | -0.015 | -0.015 | -0.03 | -0.015 | -0.015 | -0.015 | -0.015 | -0.015 | -0.015 | -0.015 | -0.015 | -0.015 | -0.015 | -0.015 | -0.015 | -0.015 | -0.015 | -0.015 | -0.015 | -0.015 | -0.015 |
| torque_rate |  |  |  |  |  | -0.02 |  |  |  |  |  |  |  | -0.01 | -0.01 | -0.01 | -0.01 | -0.01 | -0.01 | -0.01 | -0.01 |  |  |  | -0.01 | -0.01 | -0.01 | -0.01 |
| feet_impact |  |  |  |  |  | -2 |  |  |  |  |  |  |  | -2 | -2 | -2 | -2 | -2 | -2 | -2 | -2 |  |  |  | -2 | -2 | -2 | -2 |
| stand_still |  |  |  |  |  |  |  |  |  |  |  | -0.5 | -0.5 | -0.5 | -0.5 | -0.5 | -0.5 | -0.5 | -0.5 | -0.5 | -0.5 |  |  | -0.5 | -0.5 | -0.5 | -0.5 | -0.5 |
| stand_feet_load |  |  |  |  |  |  |  |  |  |  |  |  | 0.5 | 0.5 | 0.5 | 0.5 | 0.5 | 0.5 | 0.5 | 0.5 | 0.5 |  |  | 0.5 | 0.5 | 0.5 | 0.5 | 0.5 |
| low_support |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  | -0.5 |  | -1 | -1 | -1 | -1 |  |  |  | -1 | -1 | -1 | -1 |
| gait_sync |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  | 1 | 1 | 1 | 1 |  |  |  | 1 | 1 | 1 | 1 |
| air_time_variance |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  | -1 | -1 | -1 | -1 |  |  |  | -1 | -1 | -1 | -1 |
| long_swing |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  | -1 | -1 | -1 | -1 |  |  |  | -1 | -1 | -1 | -1 |
| swing_height |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  | -2 | -2 | -2 | -2 |  |  |  | -2 | -2 | -2 | -2 |
| knee_overbend |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  | -0.5 |  |  |  |  |  |  |  |
| torque_budget |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  | -0.5 | -0.5 | -0.5 | -0.5 |
| *source* | run | run | run | run | run | run | run | run | run | run | run | run | run | run | run | run | run | run | run | run | run | resolved | resolved | resolved | run | run | run | run |

#### Settings per phase (from the same configs)

| setting | G1/G3 base | D | E | F | H | I | H_rough | J | K | L | M | N | O_hw | O2_uni | O2_step | O3_nohop | O3_rigid | O4 | O4_v8soft | O5 | O6 | P1 | P2 | P3 | R1 | R2 | R2b | R2b_ext |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| task | flat_velocity | flat_velocity | flat_velocity | flat_velocity | flat_velocity | flat_velocity | rough_velocity | rough_velocity | rough_velocity | rough_velocity | rough_velocity | rough_velocity | rough_velocity | rough_velocity | rough_velocity | rough_velocity | rough_velocity | rough_velocity | rough_velocity | rough_velocity | rough_velocity | rough_velocity | rough_velocity | rough_velocity | rough_velocity | rough_velocity | rough_velocity | rough_velocity |
| robot | astra | astra_stance2 | astra_stance2 | astra_stance2 | astra_stance2 | astra_stance2 | astra_stance2 | astra_stance2 | astra_stance2 | astra_stance2 | astra_stance2 | astra_stance2 | astra_stance3 | astra_stance3 | astra_stance3 | astra_stance3 | astra_stance3 | astra_stance3 | astra_stance3_v8 | astra_stance4 | astra_stance4 | astra_stance4_j | astra_stance4 | astra_stance4 | astra_stance3_v8b | astra_stance3_v8b | astra_stance3_v8b | astra_stance3_v8b |
| max_iter (abs end) | 1500 | 1500 | 1500 | 1500 | 1500 | 1500 | 1500 | 3000 | 1500 | 1500 | 1500 | 1500 | 3000 | 1500 | 1500 | 1500 | 1500 | 1500 | 3000 | 1500 | 3000 | 1500 | 1500 | 1500 | 3000 | 1500 | 1500 | 3000 |
| save_int | 100 | 100 | 100 | 100 | 100 | 100 | 100 | 100 | 100 | 100 | 100 | 100 | 100 | 100 | 100 | 100 | 100 | 100 | 50 | 50 | 50 | 50 | 50 | 50 | 50 | 50 | 50 | 50 |
| clipped_stop |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  | {"threshold":0.35,"window":50,"after":300} |  |  | None | None | None | {"threshold":0.35,"window":50,"after":300} | {"threshold":0.35,"window":50,"after":600} | {"threshold":0.35,"window":50,"after":600,"dead_threshold":0.98,"dead_after":100} | {"threshold":0.35,"window":50,"after":600,"dead_threshold":0.98,"dead_after":100} |
| clip@0 | True | True | True | True | True | True | True | True | True | True | True | True | True | True | True | True | True | True | True | True | True | True | True | True | True | True | True | True |
| vx | [-1.0, 1.0] | [-1.0, 1.0] | [-1.0, 1.0] | [-1.0, 1.0] | [-1.0, 1.0] | [-1.0, 1.0] | [-1.0, 1.0] | [-1.0, 1.0] | [-1.0, 1.0] | [-1.0, 1.0] | [-1.0, 1.0] | [-1.0, 1.0] | [-0.2, 0.3] | [-0.2, 0.3] | [-0.2, 0.3] | [-0.2, 0.3] | [-0.2, 0.3] | [-0.2, 0.3] | [-0.2, 0.3] | [-0.3, 0.6] | [-0.3, 0.6] | [-1.0, 1.0] | [-1.0, 1.0] | [-1.0, 1.0] | [-0.2, 0.3] | [-0.2, 0.3] | [-0.2, 0.3] | [-0.2, 0.3] |
| vy | [-0.5, 0.5] | [-0.5, 0.5] | [-0.5, 0.5] | [-0.5, 0.5] | [-0.5, 0.5] | [-0.5, 0.5] | [-0.5, 0.5] | [-0.5, 0.5] | [-0.5, 0.5] | [-0.5, 0.5] | [-0.5, 0.5] | [-0.5, 0.5] | [-0.15, 0.15] | [-0.15, 0.15] | [-0.15, 0.15] | [-0.15, 0.15] | [-0.15, 0.15] | [-0.15, 0.15] | [-0.15, 0.15] | [-0.25, 0.25] | [-0.25, 0.25] | [-0.5, 0.5] | [-0.5, 0.5] | [-0.5, 0.5] | [-0.15, 0.15] | [-0.15, 0.15] | [-0.15, 0.15] | [-0.15, 0.15] |
| wz | [-1.0, 1.0] | [-1.0, 1.0] | [-1.0, 1.0] | [-1.0, 1.0] | [-1.0, 1.0] | [-1.0, 1.0] | [-1.0, 1.0] | [-1.0, 1.0] | [-1.0, 1.0] | [-1.0, 1.0] | [-1.0, 1.0] | [-1.0, 1.0] | [-0.5, 0.5] | [-0.5, 0.5] | [-0.5, 0.5] | [-0.5, 0.5] | [-0.5, 0.5] | [-0.5, 0.5] | [-0.5, 0.5] | [-0.8, 0.8] | [-0.8, 0.8] | [-1.0, 1.0] | [-1.0, 1.0] | [-1.0, 1.0] | [-0.5, 0.5] | [-0.5, 0.5] | [-0.5, 0.5] | [-0.5, 0.5] |
| stand_frac | 0.1 | 0.1 | 0.1 | 0.1 | 0.1 | 0.1 | 0.1 | 0.1 | 0.1 | 0.1 | 0.1 | 0.1 | 0.2 | 0.2 | 0.2 | 0.2 | 0.2 | 0.2 | 0.2 | 0.2 | 0.2 | 0.1 | 0.1 | 0.2 | 0.2 | 0.2 | 0.2 | 0.2 |
| resample_s | 10.0 | 10.0 | 10.0 | 10.0 | 10.0 | 10.0 | 10.0 | 10.0 | 10.0 | 10.0 | 10.0 | 10.0 | 5.0 | 5.0 | 5.0 | 5.0 | 5.0 | 5.0 | 5.0 | 5.0 | 5.0 | 10.0 | 10.0 | 10.0 | 5.0 | 5.0 | 5.0 | 5.0 |
| heading_frac |  |  |  |  |  |  |  |  | 0.7 | 0.0 | 0.0 | 0.0 | 0.7 | 0.7 | 0.7 | 0.7 | 0.7 | 0.7 | 0.7 | 0.7 | 0.7 | 0.0 | 0.0 | 0.0 | 0.3 | 0.3 | 0.3 | 0.3 |
| slow_frac |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  | 0.0 |  | 0.5 | 0.0 | 0.0 | 0.5 | 0.0 | 0.0 | 0.0 | 0.0 |
| slow_ranges |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  | None |  | {"lin_vel_x":[-0.2,0.3],"lin_vel_y":[-0.15,0.15],"ang_vel_z":[-0.5,0.5]} | None | None | {"lin_vel_x":[-0.2,0.3],"lin_vel_y":[-0.15,0.15],"ang_vel_z":[-0.5,0.5]} | None | None | None | None |
| min_moving |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  | 0.0 | 0.0 | 0.0 | 0.1 | 0.1 | 0.1 | 0.1 |
| ramp_lin_acc |  |  |  |  |  |  |  |  |  |  |  |  | 0.4 | 0.4 | 0.4 | 0.4 | 0.4 | 0.4 | 0.4 | 0.4 | 0.4 | None | None | None | 0.4 | 0.4 | 0.4 | 0.4 |
| ramp_ang_acc |  |  |  |  |  |  |  |  |  |  |  |  | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 | None | None | None | 1.0 | 1.0 | 1.0 | 1.0 |
| action scale_mode | effort_relative | effort_relative | effort_relative | absolute | absolute | absolute | absolute | absolute | absolute | absolute | absolute | absolute | absolute | absolute | absolute | absolute | absolute | absolute | absolute | absolute | absolute | absolute | absolute | absolute | absolute | absolute | absolute | absolute |
| action scale | 0.25 | 0.25 | 0.25 | 0.25 | 0.25 | 0.25 | 0.25 | 0.25 | 0.25 | 0.25 | 0.25 | 0.25 | 0.25 | 0.25 | 0.25 | 0.25 | 0.25 | 0.25 | 0.25 | 0.25 | 0.25 | 0.25 | 0.25 | 0.25 | 0.25 | 0.25 | 0.25 | 0.25 |
| tracking_sigma | 0.25 | 0.25 | 0.25 | 0.25 | 0.25 | 0.25 | 0.25 | 0.25 | 0.25 | 0.25 | 0.25 | 0.25 | 0.05 | 0.05 | 0.05 | 0.05 | 0.05 | 0.05 | 0.05 | 0.05 | 0.05 | 0.25 | 0.25 | 0.05 | 0.05 | 0.05 | 0.05 | 0.05 |
| ang_tracking_sigma |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  | None | None | None | 0.02 | 0.02 | 0.02 | 0.02 |
| min_command |  |  |  |  |  |  |  |  |  |  |  |  | 0.03 | 0.03 | 0.03 | 0.03 | 0.03 | 0.03 | 0.03 | 0.03 | 0.03 | 0.1 | 0.1 | 0.03 | 0.03 | 0.03 | 0.03 | 0.03 |
| air_time_target | 0.5 | 0.5 | 0.5 | 0.5 | 0.5 | 0.5 | 0.5 | 0.5 | 0.5 | 0.5 | 0.5 | 0.5 | 0.5 | 0.25 | 0.25 | 0.25 | 0.25 | 0.25 | 0.25 | 0.25 | 0.25 | 0.5 | 0.5 | 0.5 | 0.25 | 0.25 | 0.25 | 0.25 |
| air_time_max_bonus |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  | 0.0 | None | 0.0 | 0.0 | 0.0 | 0.0 | None | None | None | 0.0 | 0.0 | 0.0 | 0.0 |
| air_time_min_cmd |  |  |  |  |  |  |  |  |  |  |  |  |  | 0.1 | 0.1 | 0.1 | 0.1 | 0.1 | 0.1 | 0.1 | 0.1 | None | None | 0.1 | 0.1 | 0.1 | 0.1 | 0.1 |
| clear_target |  | 0.07 | 0.07 | 0.07 | 0.07 | 0.07 | 0.07 | 0.07 | 0.07 | 0.07 | 0.07 | 0.07 | 0.07 | 0.07 | 0.07 | 0.07 | 0.07 | 0.07 | 0.07 | 0.07 | 0.07 | 0.07 | 0.07 | 0.07 | 0.07 | 0.07 | 0.07 | 0.07 |
| clear_std |  | 0.01 | 0.01 | 0.01 | 0.01 | 0.01 | 0.01 | 0.01 | 0.01 | 0.01 | 0.01 | 0.01 | 0.01 | 0.01 | 0.01 | 0.01 | 0.01 | 0.01 | 0.01 | 0.01 | 0.01 | 0.01 | 0.01 | 0.01 | 0.01 | 0.01 | 0.01 | 0.01 |
| knee_min_bend |  | 0.9 | 0.9 | 0.9 | 0.9 | 0.9 | 0.9 | 0.9 | 0.9 | 0.9 | 0.9 | 0.9 | 0.9 | 0.9 | 0.9 | 0.9 | 0.9 | 0.9 | 0.9 | 0.9 | 0.9 | 0.9 | 0.9 | 0.9 | 0.9 | 0.9 | 0.9 | 0.9 |
| knee_max_bend |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  | 1.35 |  | 1.35 | 1.35 | 1.35 | 1.35 | 1.35 | 1.35 | 1.35 | 1.35 |
| base_height_band |  | [0.43, 0.47] | [0.43, 0.47] | [0.43, 0.47] | [0.43, 0.47] | [0.43, 0.47] | [0.43, 0.47] | [0.43, 0.47] | [0.43, 0.47] | [0.43, 0.47] | [0.46, 0.5] | [0.43, 0.47] | [0.4157, 0.4507] | [0.4157, 0.4507] | [0.4157, 0.4507] | [0.4157, 0.4507] | [0.4157, 0.4507] | [0.4157, 0.4507] | [0.4157, 0.4507] | [0.4392, 0.4742] | [0.4392, 0.4742] | [0.4084, 0.4484] | [0.4084, 0.4484] | [0.4084, 0.4484] | [0.4157, 0.4507] | [0.4157, 0.4507] | [0.4157, 0.4507] | [0.4157, 0.4507] |
| torques_rated_ref |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  | None | [5, 5, 5] | [5, 5, 5] | None | [5, 5, 5] | [5, 5, 5] | None | None | None | None |
| torque_budget_nm |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  | 22.0 | 22.0 | 22.0 | 22.0 | 22.0 | 22.0 | 22.0 |
| impact_k |  |  |  |  | 1.5 | 3.0 | 1.5 | 1.5 | 1.5 | 1.5 | 1.5 | 1.5 | 1.5 | 3.0 | 3.0 | 3.0 | 3.0 | 3.0 | 3.0 | 3.0 | 3.0 | 1.5 | 1.5 | 1.5 | 3.0 | 3.0 | 3.0 | 3.0 |
| support_min_feet |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  | 3 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 2 |
| swing_h_target |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  | 0.08 | 0.08 | 0.08 | 0.08 | 0.08 | 0.08 | 0.08 | 0.08 | 0.08 | 0.08 | 0.08 |
| promote_rule |  |  |  |  |  |  |  |  |  |  |  |  | commanded_path | commanded_path | commanded_path | commanded_path | commanded_path | commanded_path | commanded_path | commanded_path | commanded_path | distance | distance | distance | commanded_path | commanded_path | commanded_path | commanded_path |
| promote_req_timeout |  |  |  |  |  |  |  | True | True | True | True | True | True | True | True | True | True | True | True | True | True | True | True | True | True | True | True | True |
| bad_orient_rad | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 | None | None | None | None | None | None | None | None | None | None | None | None | None | None | None | None | None | None | None | None | None | None |

#### Reward ramps (env steps; 24 steps = 1 PPO iteration; weight x scale, linear from start_scale at start_steps to 1 at end_steps)

| phase | ramps |
|---|---|
| E | torques_rated: 0.0x @7200 -> 1x @24000 (iter 300-1000) |
| F | torques_rated: 0.0x @7200 -> 1x @24000 (iter 300-1000) |
| H | torques_rated: 0.0x @7200 -> 1x @24000 (iter 300-1000) |
| I | torques_rated: 0.0x @7200 -> 1x @24000 (iter 300-1000); torque_rate: 0.25x @2400 -> 1x @12000 (iter 100-500) |
| H_rough | torques_rated: 0.0x @7200 -> 1x @24000 (iter 300-1000) |
| J | torques_rated: 0.0x @7200 -> 1x @24000 (iter 300-1000) |
| K | torques_rated: 0.0x @7200 -> 1x @24000 (iter 300-1000) |
| L | torques_rated: 0.0x @7200 -> 1x @24000 (iter 300-1000) |
| M | torques_rated: 0.0x @7200 -> 1x @24000 (iter 300-1000) |
| N | torques_rated: 0.0x @7200 -> 1x @24000 (iter 300-1000) |
| O_hw | torques_rated: 0.0x @7200 -> 1x @24000 (iter 300-1000) |
| O2_uni | torques_rated: 0.0x @7200 -> 1x @24000 (iter 300-1000); torque_rate: 0.25x @2400 -> 1x @12000 (iter 100-500) |
| O2_step | torques_rated: 0.0x @7200 -> 1x @24000 (iter 300-1000); torque_rate: 0.25x @2400 -> 1x @12000 (iter 100-500) |
| O3_nohop | torques_rated: 0.0x @7200 -> 1x @24000 (iter 300-1000); torque_rate: 0.25x @2400 -> 1x @12000 (iter 100-500) |
| O3_rigid | torques_rated: 0.0x @7200 -> 1x @24000 (iter 300-1000); torque_rate: 0.25x @2400 -> 1x @12000 (iter 100-500) |
| O4 | torques_rated: 0.0x @7200 -> 1x @24000 (iter 300-1000); torque_rate: 0.25x @2400 -> 1x @12000 (iter 100-500); air_time_variance: 0.25x @2400 -> 1x @12000 (iter 100-500); low_support: 0.25x @2400 -> 1x @12000 (iter 100-500); long_swing: 0.25x @2400 -> 1x @12000 (iter 100-500); swing_height: 0.25x @2400 -> 1x @12000 (iter 100-500) |
| O4_v8soft | torques_rated: 0.0x @7200 -> 1x @24000 (iter 300-1000); torque_rate: 0.25x @2400 -> 1x @12000 (iter 100-500); air_time_variance: 0.25x @2400 -> 1x @12000 (iter 100-500); low_support: 0.25x @2400 -> 1x @12000 (iter 100-500); long_swing: 0.25x @2400 -> 1x @12000 (iter 100-500); swing_height: 0.25x @2400 -> 1x @12000 (iter 100-500) |
| O5 | torques_rated: 0.0x @7200 -> 1x @24000 (iter 300-1000); torque_rate: 0.25x @2400 -> 1x @12000 (iter 100-500); air_time_variance: 0.25x @2400 -> 1x @12000 (iter 100-500); low_support: 0.25x @2400 -> 1x @12000 (iter 100-500); long_swing: 0.25x @2400 -> 1x @12000 (iter 100-500); swing_height: 0.25x @2400 -> 1x @12000 (iter 100-500) |
| O6 | torques_rated: 0.0x @7200 -> 1x @24000 (iter 300-1000); torque_rate: 0.25x @2400 -> 1x @12000 (iter 100-500); air_time_variance: 0.25x @2400 -> 1x @12000 (iter 100-500); low_support: 0.25x @2400 -> 1x @12000 (iter 100-500); long_swing: 0.25x @2400 -> 1x @12000 (iter 100-500); swing_height: 0.25x @2400 -> 1x @12000 (iter 100-500); knee_overbend: 0.25x @2400 -> 1x @12000 (iter 100-500); feet_stumble: 0.25x @2400 -> 1x @12000 (iter 100-500) |
| P1 | torques_rated: 0.0x @7200 -> 1x @24000 (iter 300-1000) |
| P2 | torques_rated: 0.0x @7200 -> 1x @24000 (iter 300-1000) |
| P3 | torques_rated: 0.0x @7200 -> 1x @24000 (iter 300-1000) |
| R1 | torques_rated: 0.0x @7200 -> 1x @24000 (iter 300-1000); torque_rate: 0.25x @2400 -> 1x @12000 (iter 100-500); air_time_variance: 0.25x @2400 -> 1x @12000 (iter 100-500); low_support: 0.25x @2400 -> 1x @12000 (iter 100-500); long_swing: 0.25x @2400 -> 1x @12000 (iter 100-500); swing_height: 0.25x @2400 -> 1x @12000 (iter 100-500); torque_budget: 0.0x @7200 -> 1x @24000 (iter 300-1000) |
| R2 | torques_rated: 0.0x @7200 -> 1x @24000 (iter 300-1000); torque_rate: 0.25x @2400 -> 1x @12000 (iter 100-500); air_time_variance: 0.25x @2400 -> 1x @12000 (iter 100-500); low_support: 0.25x @2400 -> 1x @12000 (iter 100-500); long_swing: 0.25x @2400 -> 1x @12000 (iter 100-500); swing_height: 0.25x @2400 -> 1x @12000 (iter 100-500); torque_budget: 0.0x @7200 -> 1x @24000 (iter 300-1000) |
| R2b | torques_rated: 0.0x @7200 -> 1x @24000 (iter 300-1000); torque_rate: 0.25x @2400 -> 1x @12000 (iter 100-500); air_time_variance: 0.25x @2400 -> 1x @12000 (iter 100-500); low_support: 0.25x @2400 -> 1x @12000 (iter 100-500); long_swing: 0.25x @2400 -> 1x @12000 (iter 100-500); swing_height: 0.25x @2400 -> 1x @12000 (iter 100-500); torque_budget: 0.0x @7200 -> 1x @24000 (iter 300-1000); base_height_band: 0.0x @0 -> 1x @4800 (iter 0-200); feet_slip: 0.0x @0 -> 1x @4800 (iter 0-200) |
| R2b_ext | torques_rated: 0.0x @7200 -> 1x @24000 (iter 300-1000); torque_rate: 0.25x @2400 -> 1x @12000 (iter 100-500); air_time_variance: 0.25x @2400 -> 1x @12000 (iter 100-500); low_support: 0.25x @2400 -> 1x @12000 (iter 100-500); long_swing: 0.25x @2400 -> 1x @12000 (iter 100-500); swing_height: 0.25x @2400 -> 1x @12000 (iter 100-500); torque_budget: 0.0x @7200 -> 1x @24000 (iter 300-1000); base_height_band: 0.0x @0 -> 1x @4800 (iter 0-200); feet_slip: 0.0x @0 -> 1x @4800 (iter 0-200) |
### Unresolved, inferred or caveats

- **A0, A1, A5**: not named anywhere in docs/orchestration.md or gpu_tasks.md. I mapped A0/A1 to the G1/G3 baseline runs (inference). A5 not found.
- **Never-trained presets** (no run config; numbers resolved from current code, may differ from what would have been trained then): astra_G, astra_I_rough, astra_K_amp (AMP, `algo.name: amp`, style/task reward 0.5/0.5, 3000 it.; not a PPO reward change), astra_P1_stance, astra_P2_robot, astra_P3_slow. No P results exist in docs; the phase P table columns are resolved-only.
- **astra_G** is in the lineage and was picked as the next step after F, but was never run (H superseded it); not in the weights table (identical to F except flat_orientation -0.2 and rough terrain).
- The A6 resume source (K model_1500) is inferred from the Log text ("terrain curriculum restarts on resume, mean level about 2.5 at iteration 1501"); the run config just records max_iterations 3000. R2b_ext resume source is from the spec/orchestration (model_1500 of R2b), not read from a flag.
- O6 run config says max_iterations 3000 and status.json says 4400 (continued by hand); O4_v8soft / R1 / R2b_ext record the absolute end (3000) because `--resume` adds on top.
- Dates are preset-file commit dates (git) or orchestration dates; K/L/M/N presets were committed 11-29 but specified 11-27. Phase P/O6/v8soft/R1/R2 all 12-09.
- Resolved-vs-run drift exists for every old preset (see top); diffs in this file are run-vs-run when both runs exist (all phases except P1-P3, where resolved-vs-resolved is used).
- Run directory choice for K was `astra_K_heading_s0` (11-27/29); a later `20261206_193734_astra_stance2_s0` also carries preset astra_K_heading but with the corrected robot (a 12-06 check run, not used).
- Weight table: `torques` -2e-4 exists only in the baseline and D; everything else is a gait/cost term added later. min/max "ramp" scale applies multiplicatively to the weight shown.
- Outcome quotes are verbatim or tightly paraphrased from orchestration.md (line numbers as of 2026-12-10, may shift) and gpu_tasks.md. gpu_tasks.md G4/G5 hold the D/E/F/H/I design tables and verdicts but not the numbers; numbers are in orchestration.md 839-885.
