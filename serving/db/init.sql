-- таблицы сервиса; 

-- готовые списки модели: до 10 объявлений для пары (пользователь, опорное)
CREATE TABLE recommendations (
    user_id       integer     NOT NULL,
    item_id       integer     NOT NULL,
    items         integer[]   NOT NULL,
    model_version text,
    updated_at    timestamptz NOT NULL DEFAULT now(),
    PRIMARY KEY (user_id, item_id)
);

-- запасной список группы (микрокатегория, регион): популярные объявления
CREATE TABLE fallback (
    microcat_id integer   NOT NULL,
    region_id   integer   NOT NULL,
    items       integer[] NOT NULL,
    PRIMARY KEY (microcat_id, region_id)
);

-- группа каждого активного объявления
CREATE TABLE item_group (
    item_id     integer PRIMARY KEY,
    microcat_id integer NOT NULL,
    region_id   integer NOT NULL
);
