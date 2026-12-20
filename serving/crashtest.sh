base_url='http://127.0.0.1:8000'

known_user='880210048'
known_item='-1888822774'
other_user='1'
unknown_item='1'

echo '1. Проверка сервиса'
curl -sS "${base_url}/health"
echo -e '\n'

echo '2. Пара из запросов Stepik, ожидается готовый список модели'
curl -sS "${base_url}/recommend?user_id=${known_user}&item_id=${known_item}"
echo -e '\n'

echo '3. Чужая пара известного объявления, ожидается запасной список группы'
curl -sS "${base_url}/recommend?user_id=${other_user}&item_id=${known_item}"
echo -e '\n'

echo '4. Неизвестное объявление, ожидается ответ 404'
curl -sS -w ' код %{http_code}' \
  "${base_url}/recommend?user_id=${known_user}&item_id=${unknown_item}"
echo -e '\n'

echo '5. Метрики сервиса'
curl -sS "${base_url}/metrics" | grep '^i2i_'
echo -e '\n'
