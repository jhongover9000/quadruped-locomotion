# Released policies

Policies approved for hardware, exported by `scripts/export_policy.py` and tracked with
Git LFS (`.onnx` and `.pt` under this folder; see `.gitattributes`). One folder per release:

    <algo>_<task>_<robot>_v<N>/
        policy.onnx        the actor; input "obs" [batch, n_obs], output "action" [batch, 12],
                           observation normalization baked in
        model.pt           the PyTorch checkpoint it was exported from
        policy_spec.json   the machine-readable contract: observation terms and slices, joint
                           order and default pose, action mapping, kp/kd and torque limits,
                           control rate, command ranges, hardware sign/offset, source run,
                           checkpoint and git commit
        config.yaml        the exact training config
        robot.yaml         the robot section of that config
        eval/              course/tour summaries (--eval) and the plain-MuJoCo sim2sim result
                           (--sim2sim, eval/sim2sim/)
        README.md          Hugging Face model card: what the policy is, the contract in prose,
                           evaluation, known limits, how to run it; the hardware test outcome
                           goes here

Make one with

    python scripts/export_policy.py outputs/ppo/rough_velocity/<run>/ --checkpoint model_N.pt \
        --name <release> --eval outputs/courses/<course>/ --sim2sim

It refuses to overwrite an existing release without `--force`. Publishing on the Hugging
Face Hub (pick a license first; the model card has a TODO for it):

    hf upload <user>/<release> policies/released/<release> . --private
