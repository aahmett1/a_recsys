import os
import time

from fastapi import FastAPI, HTTPException
from prometheus_client import Counter, Histogram
from prometheus_fastapi_instrumentator import Instrumentator
from psycopg_pool import ConnectionPool


DB_URL = os.environ['DATABASE_URL']

SQL_RECS = '''
SELECT items, model_version FROM recommendations
WHERE user_id = %s AND item_id = %s
'''

SQL_FALLBACK = '''
SELECT f.items FROM item_group g
JOIN fallback f ON f.microcat_id = g.microcat_id AND f.region_id = g.region_id
WHERE g.item_id = %s
'''


model_total = Counter(
    'i2i_model',
    'Ответы готовым списком модели'
)

fallback_total = Counter(
    'i2i_fallback',
    'Ответы запасным списком группы объявления'
)

not_found_total = Counter(
    'i2i_not_found',
    'Неизвестные объявления, ответ 404'
)

latency = Histogram(
    'i2i_request_seconds',
    'Время ответа /recommend в секундах',
    buckets=[0.001, 0.0025, 0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1]
)


pool = ConnectionPool(DB_URL, max_size=10, open=True)

app = FastAPI(title='i2i recommendations')
Instrumentator().instrument(app).expose(app)


def query(sql, params):
    with pool.connection() as conn:
        return conn.execute(sql, params).fetchone()


@app.get('/health')
def health():
    query('SELECT 1', None)
    return {'status': 'ok'}


@app.get('/recommend')
def recommend(
    user_id: int,
    item_id: int,
    k: int = 10
):
    start = time.time()

    row = query(SQL_RECS, (user_id, item_id))

    if row is not None:
        model_total.inc()
        latency.observe(time.time() - start)
        return {
            'user_id': user_id,
            'item_id': item_id,
            'source': 'model',
            'items': row[0][:k],
            'model_version': row[1]
        }

    row = query(SQL_FALLBACK, (item_id,))

    if row is None:
        not_found_total.inc()
        latency.observe(time.time() - start)
        raise HTTPException(404, f'объявление {item_id} не найдено')

    items = [i for i in row[0] if i != item_id]

    fallback_total.inc()
    latency.observe(time.time() - start)

    return {
        'user_id': user_id,
        'item_id': item_id,
        'source': 'fallback',
        'items': items[:k],
        'model_version': None
    }
