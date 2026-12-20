import csv
import http.client
import threading
import time


SECONDS = 30
THREADS = 8
ANSWER = 'answer.csv'


pairs = []
with open(ANSWER) as f:
    for row in csv.DictReader(f):
        parts = row['request_id'].split('_')
        pairs.append((parts[1], parts[2]))

times = []
errors = []
start = time.time()


def worker(n):
    conn = http.client.HTTPConnection('127.0.0.1', 8000)
    i = n
    while time.time() < start + SECONDS:
        user, item = pairs[i % len(pairs)]
        t = time.time()
        conn.request('GET', f'/recommend?user_id={user}&item_id={item}')
        response = conn.getresponse()
        response.read()
        times.append(time.time() - t)
        if response.status != 200:
            errors.append(response.status)
        i += THREADS


threads = []
for n in range(THREADS):
    threads.append(threading.Thread(target=worker, args=(n,)))
for t in threads:
    t.start()
for t in threads:
    t.join()

times.sort()
print('Запросов:', len(times))
print('Ошибок:', len(errors))
print('В секунду:', round(len(times) / SECONDS))
print('p50, мс:', round(times[int(len(times) * 0.50)] * 1000, 1))
print('p95, мс:', round(times[int(len(times) * 0.95)] * 1000, 1))
print('p99, мс:', round(times[int(len(times) * 0.99)] * 1000, 1))
