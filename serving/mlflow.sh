cd "$(dirname "$0")"
[ -f .env ] || cp .env.example .env

set -a
. ./.env
set +a

../.venv/bin/mlflow server \
  --host 0.0.0.0 \
  --allowed-hosts 'localhost:*,127.0.0.1:*,host.docker.internal:*' \
  --port ${MLFLOW_PORT} \
  --workers 1 \
  --backend-store-uri sqlite:///../artifacts/mlflow/mlflow.db \
  --artifacts-destination ../artifacts/mlflow/artifacts
