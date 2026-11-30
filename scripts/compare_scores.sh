#!/bin/sh
set -eu

cd "$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd)"
ROOT=/scratch/cregnier/WORK_lagrangian/AdvectionRK4
ZONE=ZONE_180W180E-90S90N
GLOENS=Parcels_Drift-GLOENS_FCST_AdvectionRK4_drift28_dt15_20240104-20241231_domcfg_v31
GLOW=Parcels_Drift-GLOW_FCST_AdvectionRK4_drift9_dt15_20240104-20241231
GLO12=Parcels_Drift-GLO12_FCST_AdvectionRK4_drift10_dt15_20240103-20241231
GLO12_025=Parcels_Drift-GLO12_025_FCST_AdvectionRK4_drift10_dt15_20240104-20241231
GLONET=Parcels_Drift-GLONET_FCST_AdvectionRK4_drift10_dt15_20240103-20241231

GLOENS_file="$ROOT/DRIFT_GLOENS/$GLOENS/$ZONE/${GLOENS}_drift-observations.pkl"
GLOW_file="$ROOT/DRIFT_GLOW/$GLOW/$ZONE/${GLOW}_drift-observations.pkl"
GLO12_file="$ROOT/DRIFT_GLO12/$GLO12/$ZONE/${GLO12}_drift-observations.pkl"
GLO12_025_file="$ROOT/DRIFT_GLO12_025/$GLO12_025/$ZONE/${GLO12_025}_drift-observations.pkl"
GLONET_file="$ROOT/DRIFT_GLONET/$GLONET/$ZONE/${GLONET}_drift-observations.pkl"

"${PYTHON:-python}" scripts/compare_system_separation.py \
    --system GLOENS "$GLOENS_file" \
    --system GLO12 "$GLO12_file" \
    --system GLO12_025 "$GLO12_025_file" \
    --system GLONET "$GLONET_file" \
    --system GLONET3 "$GLOW_file" \
    --region all \
    --region-reference-day 1 \
    --regions-dir /scratch/cregnier/WORK_lagrangian/REGIONS \
    --output imgs/AdvectionRK4/regional/separation.png \
    "$@"
