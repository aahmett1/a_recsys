cd "$(dirname "$0")"

echo '1. Airflow в Docker'
docker compose -p i2i-airflow -f airflow/docker-compose.yaml down

echo '2. MLflow'
kill -- -$(cat .run/mlflow.pid)

echo '3. Контейнеры'
docker compose stop
