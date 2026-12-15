# source env.sh from the repo root. Paths can be overridden before sourcing.
ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
export DATA_ROOT=${DATA_ROOT:-$ROOT} EVAL_ROOT=${EVAL_ROOT:-$ROOT}
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-4} OMP_WAIT_POLICY=passive NCPU=${NCPU:-4} NJ=${NJ:-2}
PY=${PY:-python}
