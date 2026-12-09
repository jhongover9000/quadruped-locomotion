#!/usr/bin/env bash
# Kamil-style rollout screens (scripts/eval_rollout.py, 10 envs per clip, DR + obs noise on) for the
# final ssoftb checkpoint and, as a same-conditions baseline, P_dtight 60k. All screens use the robot-side
# model: PACE actuator + real mass/COM.
#   accept  : stiff contact 0.01-0.02, 20 ms delay, Kamil's 9 clips + 3 clip->hold recovery clips
#   soft    : soft contact 0.005-0.08 (P_dtight fell once here), 20 ms, 5 clips + recovery clips
#   delay40 : stiff contact, 40 ms delay (top of the ssoftb training range), the 9 clips
set -u
cd "$(dirname "$0")/.."          # third_party/supermimic
PY=${PY:-python}
D=data/npz/astra_hw
OUT=${OUT:-logs/ssoftb_eval}; mkdir -p "$OUT"
SSOFTB=${SSOFTB:-logs/ssoftb/ckpt_0070000.pt}
NAME=${NAME:-ssoftb70k}          # results are $OUT/${NAME}_<screen>.json
BASELINE=${BASELINE:-1}         # 0: skip the P_dtight 60k baseline
if [ "$BASELINE" = 1 ]; then
  PDTIGHT=${PDTIGHT:?set PDTIGHT to the converted P_dtight 60k checkpoint (scripts/convert_windows_ckpt.py), or BASELINE=0}
fi
echo "ssoftb checkpoint: $SSOFTB"

CLIPS9="synthetic_hold_still astra_trot_avanti_20261127t121710_01896 astra_trot_gira_20261127t122443_02472
 astra_trot_avanti_20261127t122443_02466 astra_trot_curva_20261127t130054_04521 astra_trot_gira_20261127t130054_04540
 astra_trot_destra_20261127t121710_01904 astra_trot_indietro_20261127t121710_01908 astra_trot_sinistra_20261127t121710_01900"
CLIPS5="synthetic_hold_still astra_trot_avanti_20261127t121710_01896 astra_trot_gira_20261127t122443_02472
 astra_trot_avanti_20261127t122443_02466 astra_trot_curva_20261127t130054_04521"
HOLD="astra_trot_gira_20261127t122443_02472_then_hold astra_trot_avanti_20261127t121710_01896_then_hold
 astra_trot_curva_20261127t130054_04521_then_hold"
npz() { for c in "$@"; do printf '%s/%s.npz ' "$D" "$c"; done; }
ov() { echo "{\"actuator\": \"pace\", \"real_mass\": true, \"dr\": {\"contact_solref_range\": [$1, $2], \"action_delay_substeps\": [0, 8]}}"; }

run() {  # name ckpt screen solref_lo solref_hi delay_ms clips...
  local name=$1 ck=$2 screen=$3 lo=$4 hi=$5 delay=$6; shift 6
  echo "=== $name / $screen (contact $lo-$hi, ${delay} ms)"
  SM_SPEC_OVERRIDES="$(ov $lo $hi)" PYTHONPATH=src $PY scripts/eval_rollout.py --ckpt "$ck" \
    --npz $(npz "$@") --envs 10 --delay-ms "$delay" --out "$OUT/${name}_${screen}.json" 2>&1 \
    | grep -v -i -E "warn|^Module|took .* ms|term_cfg.func"
}

pairs=("$NAME:$SSOFTB"); [ "$BASELINE" = 1 ] && pairs+=("P_dtight60k:$PDTIGHT")
for pair in "${pairs[@]}"; do
  n=${pair%%:*}; ck=${pair#*:}
  run "$n" "$ck" accept  0.01  0.02 20 $CLIPS9 $HOLD
  run "$n" "$ck" soft    0.005 0.08 20 $CLIPS5 $HOLD
  run "$n" "$ck" delay40 0.01  0.02 40 $CLIPS9
done
echo "EVAL DONE"
$PY scripts/check_static_pitch.py "$OUT/${NAME}"_*.json
