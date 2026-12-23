#!/usr/bin/env bash
# Run from a clean release directory with an activated Python 3.11 environment.
set -euo pipefail
umask 077
test -f web/dist/index.html
python -c "from tools.run_v5_audit import require_server; require_server(); import fastapi, uvicorn"
: "${DLT_HOME:=$HOME/.local/share/dlt-v11}"
export DLT_HOME
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export CUDA_VISIBLE_DEVICES=""
mkdir -p "$DLT_HOME"
if tmux has-session -t '=dlt-v11-api' 2>/dev/null || tmux has-session -t '=dlt-v11-worker' 2>/dev/null; then
  echo '请先检查正在运行的 V11 服务'
  exit 1
fi
python -m lab.admin inputs
if test -f "$DLT_HOME/lab.sqlite"; then python -m lab.admin backup; fi
python -c 'from lab.storage import init; init()'
python -c 'import socket; s=socket.socket(); s.bind(("127.0.0.1",18511)); s.close()'
export DLT_COMMIT="${DLT_COMMIT:-$(git rev-parse HEAD)}"
for env in DLT_HOME DLT_COMMIT OMP_NUM_THREADS OPENBLAS_NUM_THREADS MKL_NUM_THREADS NUMEXPR_NUM_THREADS CUDA_VISIBLE_DEVICES; do
  flags+=(-e "$env=${!env}")
done
py="$(command -v python)"
tmux new-session -d -s dlt-v11-api -c "$PWD" "${flags[@]}" "umask 077; exec '$py' -m uvicorn lab.api:app --no-proxy-headers --host 127.0.0.1 --port 18511 >> '$DLT_HOME/api.log' 2>&1"
tmux new-session -d -s dlt-v11-worker -c "$PWD" "${flags[@]}" "umask 077; exec '$py' -m lab.jobs >> '$DLT_HOME/worker.log' 2>&1"
for n in {1..30}; do
  if curl -fsS http://127.0.0.1:18511/ >/dev/null 2>&1 && tmux has-session -t '=dlt-v11-worker' 2>/dev/null && test -s "$DLT_HOME/access.key"; then
    echo 'V11 私有研究台已就绪'
    exit 0
  fi
  sleep 1
done
echo '启动未通过验收，检查私有日志'
exit 1
