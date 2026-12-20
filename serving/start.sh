cd "$(dirname "$0")"
mkdir -p .run
[ -f .env ] || cp .env.example .env

set -a
. ./.env
set +a

echo '1. Контейнеры: PostgreSQL, API, Prometheus, Grafana'
docker compose up -d --build

echo '2. MLflow'
setsid ./mlflow.sh > .run/mlflow.log 2>&1 &
echo $! > .run/mlflow.pid

echo '3. Airflow в Docker'
echo "AIRFLOW_UID=$(id -u)" > airflow/.env
docker compose -p i2i-airflow -f airflow/docker-compose.yaml up -d --build

echo '4. Ждём API, MLflow и Airflow'
until curl -sf http://127.0.0.1:${API_PORT}/health > /dev/null; do
  sleep 2
done
until curl -sf http://127.0.0.1:${MLFLOW_PORT}/health > /dev/null; do
  sleep 2
done
until curl -sf http://127.0.0.1:8080/api/v2/monitor/health > /dev/null; do
  sleep 2
done

echo 'Готово'
echo "API         http://127.0.0.1:${API_PORT}"
echo "Grafana     http://127.0.0.1:${GRAFANA_PORT}"
echo "Prometheus  http://127.0.0.1:${PROMETHEUS_PORT}"
echo "MLflow      http://127.0.0.1:${MLFLOW_PORT}"
echo "Airflow     http://127.0.0.1:8080"
