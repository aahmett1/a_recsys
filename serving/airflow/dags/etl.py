import os

os.environ['POLARS_MAX_THREADS'] = '16'
os.environ['NUMBA_NUM_THREADS'] = '8'
os.environ['OMP_NUM_THREADS'] = '8'
os.environ['OPENBLAS_NUM_THREADS'] = '8'
os.environ['MKL_NUM_THREADS'] = '8'

import numpy as np
import pandas as pd
import pendulum
import polars as pl
import scipy.sparse as sp
from airflow.sdk import dag, task
from numba import njit, prange
from sklearn.utils.extmath import randomized_svd


ROOT = '/opt/i2i'
RAW = f'{ROOT}/data/raw' 
PREP = f'{ROOT}/artifacts/prepared' 
FOLDS = f'{ROOT}/artifacts/folds' 
TEST = f'{ROOT}/artifacts/test_stepik'
WORK_DIR = f'{ROOT}/artifacts/runs/recommendations'

H = 3600 
DAY = 24 * H 
CUTOFFS = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10] 
CHUNK = 2000 
TEST_CHUNK = 16000 
THREADS = 8 

TRACKING_URI = 'http://host.docker.internal:5000'
DB_URL = 'postgresql://i2i:i2i_local_only@host.docker.internal:55432/i2i'
MODEL_NAME = 'reco-ranker'
BATCH = 4000 


def code_map(cat, history, col):
    values = pl.concat([cat.select(col), history.select(col)])
    values = values.unique().drop_nulls().sort(col)
    values = values.with_row_index('code')
    return values.with_columns(pl.col('code').cast(pl.Int32))


def encode(df, codes, col, name):
    codes = codes.rename({'code': name})
    return df.join(codes, on=col, how='left').drop(col)


def item_attrs(cat, history, map_mc, map_loc, map_rg):
    in_cat = encode(cat, map_mc, 'microcat_id', 'mc')
    in_cat = encode(in_cat, map_loc, 'location_id', 'loc')
    in_cat = encode(in_cat, map_rg, 'region_id', 'rg')
    hist = history.sort('event_time_offset_us')
    last = hist.group_by('item_id').agg(
        pl.col('microcat_id').last(),
        pl.col('location_id').last(),
        pl.col('region_id').last()
    )
    last = encode(last, map_mc, 'microcat_id', 'mc')
    last = encode(last, map_loc, 'location_id', 'loc')
    last = encode(last, map_rg, 'region_id', 'rg')
    last = last.join(in_cat.select('item_id'), on='item_id', how='anti')
    return pl.concat([in_cat, last])


def prep_items(cat, history, map_mc, map_loc, map_rg):
    in_cat = cat.select('item_id')
    only_history = history.select('item_id').unique()
    only_history = only_history.join(in_cat, on='item_id', how='anti')
    items = pl.concat([in_cat, only_history])
    items = items.with_row_index('item')
    items = items.with_columns(pl.col('item').cast(pl.Int32))
    items = items.with_columns((pl.col('item') < cat.height).alias('active'))
    attrs = item_attrs(cat, history, map_mc, map_loc, map_rg)
    items = items.join(attrs, on='item_id', how='left')
    items = items.with_columns(
        pl.col('mc').fill_null(-1).cast(pl.Int32),
        pl.col('loc').fill_null(-1).cast(pl.Int32),
        pl.col('rg').fill_null(-1).cast(pl.Int32)
    )
    return items.sort('item')


def prep_events(history, users, items, map_mc, map_loc, map_rg):
    types = pl.DataFrame({
        'event_type': ['view', 'favorite', 'first_text_message'],
        'et': [0, 1, 2]
    })
    types = types.with_columns(pl.col('et').cast(pl.Int8))
    events = history.join(users, on='user_id')
    events = events.join(items.select('item_id', 'item'), on='item_id')
    events = events.join(types, on='event_type')
    events = encode(events, map_mc, 'microcat_id', 'emc')
    events = encode(events, map_loc, 'location_id', 'eloc')
    events = encode(events, map_rg, 'region_id', 'erg')
    seconds = pl.col('event_time_offset_us') // 1_000_000
    events = events.select(
        'user',
        'item',
        'et',
        seconds.cast(pl.Int32).alias('ts'),
        pl.col('emc').fill_null(-1).cast(pl.Int32),
        pl.col('eloc').fill_null(-1).cast(pl.Int32),
        pl.col('erg').fill_null(-1).cast(pl.Int32)
    )
    return events.sort(['user', 'ts', 'et'])


def prep_requests(extra, stepik, users, items):
    anchors = items.select(
        pl.col('item_id').alias('anchor_item_id'),
        pl.col('item').alias('anchor')
    )
    req = extra.join(users, on='user_id')
    req = req.join(anchors, on='anchor_item_id')
    seconds = pl.col('anchor_view_offset_us') // 1_000_000
    in_stepik = pl.col('request_id').is_in(stepik['request_id'].implode())
    req = req.with_columns(
        seconds.cast(pl.Int32).alias('ats'),
        in_stepik.alias('in_stepik')
    )
    return req.select('request_id', 'user', 'anchor', 'ats', 'in_stepik')


def prepare():
    cat = pl.read_parquet(f'{RAW}/catalog.parquet')
    history = pl.read_parquet(f'{RAW}/history.parquet')
    os.makedirs(PREP, exist_ok=True)
    map_mc = code_map(cat, history, 'microcat_id')
    map_loc = code_map(cat, history, 'location_id')
    map_rg = code_map(cat, history, 'region_id')
    map_mc.write_parquet(f'{PREP}/map_microcat_id.parquet')
    map_loc.write_parquet(f'{PREP}/map_location_id.parquet')
    map_rg.write_parquet(f'{PREP}/map_region_id.parquet')
    items = prep_items(cat, history, map_mc, map_loc, map_rg)
    items.write_parquet(f'{PREP}/items.parquet')
    users = history.select('user_id').unique().sort('user_id')
    users = users.with_row_index('user')
    users = users.with_columns(pl.col('user').cast(pl.Int32))
    users.write_parquet(f'{PREP}/users.parquet')
    events = prep_events(history, users, items, map_mc, map_loc, map_rg)
    events.write_parquet(f'{PREP}/events.parquet')
    extra = pl.read_parquet(f'{RAW}/requests_extra.parquet')
    stepik = pl.read_parquet(f'{RAW}/requests.parquet')
    req = prep_requests(extra, stepik, users, items)
    req.write_parquet(f'{PREP}/req_test.parquet')


def active_items(ev, items, T):
    recent = ev.filter((pl.col('ts') >= T - 2 * DAY) & (pl.col('ts') < T))
    recent = recent.select('item').unique()
    recent = recent.with_columns(pl.lit(True).alias('_rec'))
    items_t = items.join(recent, on='item', how='left')
    active = pl.col('active') | pl.col('_rec').fill_null(False)
    items_t = items_t.with_columns(active.alias('active'))
    return items_t.drop('_rec').sort('item')


def make_requests(ev, items_t, T):
    window = (pl.col('ts') >= T - 6 * H) & (pl.col('ts') < T)
    views = ev.filter((pl.col('et') == 0) & window)
    views = views.select('user', 'item', 'ts')
    good = pl.col('active') & (pl.col('mc') >= 0) & (pl.col('rg') >= 0)
    good_items = items_t.filter(good).select('item', 'mc', 'rg', 'loc')
    views = views.join(good_items, on='item').sort(['ts', 'item'])
    req = views.group_by('user', 'mc', 'rg').agg(
        pl.col('item').last().alias('anchor'),
        pl.col('ts').last().alias('ats'),
        pl.col('loc').last().alias('aloc')
    )
    req = req.sort(['user', 'mc', 'rg']).with_row_index('rid')
    req = req.with_columns(pl.col('rid').cast(pl.Int32))
    return req.select('rid', 'user', 'anchor', 'ats', 'mc', 'rg', 'aloc')


def make_targets(ev, items_t, req, T):
    contact = pl.col('et') == 2
    window = (pl.col('ts') >= T) & (pl.col('ts') < T + DAY)
    new = ev.filter(contact & window).select('user', 'item', 'ts')
    before = ev.filter(contact & (pl.col('ts') < T))
    before = before.select('user', 'item').unique()
    new = new.join(before, on=['user', 'item'], how='anti')
    new = new.group_by('user', 'item').agg(pl.col('ts').min())
    act = items_t.filter(pl.col('active')).select('item', 'mc', 'rg')
    new = new.join(act, on='item')
    targets = req.select('rid', 'user', 'mc', 'rg', 'anchor')
    targets = targets.join(new, on=['user', 'mc', 'rg'])
    targets = targets.filter(pl.col('item') != pl.col('anchor'))
    return targets.select('rid', 'item', pl.col('ts').alias('tts'))


def known_items(items_t):
    known = (pl.col('mc') >= 0) & (pl.col('rg') >= 0)
    act = items_t.filter(pl.col('active') & known)
    return act.select('item', 'mc', 'rg', 'loc')


def recent_events(ev, T):
    window = (pl.col('ts') < T) & (pl.col('ts') >= T - 21 * DAY)
    return ev.filter(window)


def contacted_before(ev, users, T):
    cb = ev.filter((pl.col('ts') < T) & (pl.col('et') == 2))
    cb = cb.join(users, on='user', how='semi').select('user', 'item')
    return cb.unique()


def user_item_table(e, T):
    fav = pl.col('et') == 1
    uh_all = e.group_by('user', 'item', 'mc', 'rg').agg(
        (pl.col('et') == 0).sum().cast(pl.Int32).alias('uh_nview'),
        fav.sum().cast(pl.Int32).alias('uh_nfav'),
        (pl.col('et') == 2).sum().cast(pl.Int32).alias('uh_ncontact'),
        pl.col('ts').max().alias('uh_last_ts'),
        pl.col('ts').min().alias('uh_first_ts'),
        pl.col('ts').filter(fav).max().alias('uh_last_fav_ts'),
        (pl.col('ts') // DAY).n_unique().cast(pl.Int16).alias('uh_ndays'),
        (pl.col('ts') >= T - 6 * H).sum().cast(pl.Int32).alias('uh_n6h'),
        (pl.col('ts') >= T - DAY).sum().cast(pl.Int32).alias('uh_n24h')
    )
    uh_all = uh_all.filter(pl.col('uh_ncontact') == 0)
    return uh_all.drop('uh_ncontact')


def revisits(evu):
    views = evu.filter(pl.col('et') == 0)
    first_view = views.group_by('user', 'item').agg(
        pl.col('ts').min().alias('t_v0')
    )
    contacts = evu.filter(pl.col('et') == 2)
    contacts = contacts.select('user', 'item', pl.col('ts').alias('t_c'))
    contacts = contacts.join(first_view, on=['user', 'item'], how='left')
    wait = pl.col('t_c') - pl.col('t_v0')
    rv = contacts.group_by('user').agg(
        pl.len().alias('_n'),
        (wait > H).sum().alias('_r1'),
        (wait > DAY).sum().alias('_r24')
    )
    share_1h = (pl.col('_r1') + 0.3) / (pl.col('_n') + 1)
    share_1d = (pl.col('_r24') + 0.1) / (pl.col('_n') + 1)
    return rv.select(
        'user',
        share_1h.cast(pl.Float32).alias('u_revisit_1h'),
        share_1d.cast(pl.Float32).alias('u_revisit_1d')
    )


def user_table(evu, T):
    contact = pl.col('et') == 2
    week = pl.col('ts') >= T - 7 * DAY
    ustat = evu.group_by('user').agg(
        contact.sum().cast(pl.Int32).alias('u_ncontact'),
        (contact & week).sum().cast(pl.Int32).alias('u_ncontact7d'),
        week.sum().cast(pl.Int32).alias('u_nev7d'),
        (pl.col('ts') >= T - DAY).sum().cast(pl.Int32).alias('u_nev1d'),
        (pl.col('et') == 1).sum().cast(pl.Int32).alias('u_nfav'),
        pl.len().cast(pl.Int32).alias('u_nev')
    )
    return ustat.join(revisits(evu), on='user', how='left')


def group_contacts(ev_t, items_t):
    known = items_t.filter((pl.col('mc') >= 0) & (pl.col('rg') >= 0))
    c_all = ev_t.filter(pl.col('et') == 2).select('user', 'item', 'ts')
    c_all = c_all.join(known.select('item', 'mc', 'rg'), on='item')
    n_ug = pl.len().over('user', 'mc', 'rg').cast(pl.Int32)
    return c_all.with_columns(n_ug.alias('n_ug'))


def user_contacts(c_all, users):
    ucont = c_all.join(users, on='user', how='semi')
    return ucont.select('user', 'item', 'mc', 'rg', 'ts')


def contact_recency(ucont, T):
    hours = ((T - pl.col('ts').max()) / H).cast(pl.Float32)
    return ucont.group_by('user', 'mc', 'rg').agg(
        (pl.col('ts') >= T - DAY).sum().cast(pl.Int32).alias('g_nc_1d'),
        hours.alias('g_last_c_h')
    )


def co_contacts(c_all):
    latest = c_all.sort('ts', descending=True)
    by_item = latest.group_by('item', maintain_order=True).head(30)
    by_item = by_item.select(
        pl.col('item').alias('s'),
        pl.col('user').alias('u2'),
        'n_ug'
    )
    by_user = latest.group_by('user', 'mc', 'rg', maintain_order=True)
    by_user = by_user.head(20).select(
        pl.col('user').alias('u2'),
        'mc',
        'rg',
        pl.col('item').alias('cc_item')
    )
    return by_item, by_user


def contact_rate(ev_t, act):
    viewers = pl.col('user').filter(pl.col('et') == 0).n_unique()
    writers = pl.col('user').filter(pl.col('et') == 2).n_unique()
    vu = ev_t.join(act, on='item').group_by('item', 'mc', 'rg').agg(
        viewers.alias('_nu'),
        writers.alias('_nc')
    )
    group_nc = pl.col('_nc').sum().over('mc', 'rg')
    group_nu = pl.col('_nu').sum().over('mc', 'rg')
    vu = vu.with_columns((group_nc / (group_nu + 1)).alias('_g'))
    rate = (pl.col('_nc') + 20 * pl.col('_g')) / (pl.col('_nu') + 20)
    return vu.select(
        'item',
        rate.cast(pl.Float32).alias('cu_rate_s'),
        pl.col('_nu').cast(pl.Int32).alias('it_nu_21d')
    )


def location_table(e, T):
    ul = e.filter(pl.col('ts') >= T - 7 * DAY)
    ul = ul.group_by('user', 'mc', 'rg', 'loc').agg(pl.len().alias('ul_n'))
    share = pl.col('ul_n') / pl.col('ul_n').sum().over('user', 'mc', 'rg')
    rank = pl.col('ul_n').rank('ordinal', descending=True)
    return ul.with_columns(
        share.cast(pl.Float32).alias('ul_share'),
        rank.over('user', 'mc', 'rg').cast(pl.Int16).alias('ul_rank')
    )


def group_table(e, T):
    return e.group_by('user', 'mc', 'rg').agg(
        (pl.col('et') == 2).sum().cast(pl.Int32).alias('ug_ncontact'),
        pl.len().cast(pl.Int32).alias('ug_nev'),
        pl.col('item').n_unique().cast(pl.Int32).alias('ug_nitems'),
        (pl.col('ts') >= T - DAY).sum().cast(pl.Int32).alias('ug_nev1d')
    )


def pop_counts(e7, T):
    age = (T - pl.col('ts')).cast(pl.Float32)
    decay = (-age / DAY).exp()
    view = pl.col('et') == 0
    fav = pl.col('et') == 1
    contact = pl.col('et') == 2
    users_1d = pl.col('user').filter(age <= DAY).n_unique()
    return e7.group_by('item', 'mc', 'rg', 'loc').agg(
        (view.cast(pl.Float32) * decay).sum().alias('p_v_dec'),
        (fav.cast(pl.Float32) * decay).sum().alias('p_f_dec'),
        (contact.cast(pl.Float32) * decay).sum().alias('p_c_dec'),
        (view & (age <= H)).sum().cast(pl.Int32).alias('p_v_1h'),
        (view & (age <= 6 * H)).sum().cast(pl.Int32).alias('p_v_6h'),
        (view & (age <= DAY)).sum().cast(pl.Int32).alias('p_v_1d'),
        (contact & (age <= DAY)).sum().cast(pl.Int32).alias('p_c_1d'),
        (contact & (age <= 6 * H)).sum().cast(pl.Int32).alias('p_c_6h'),
        users_1d.cast(pl.Int32).alias('p_u_1d'),
        (fav & (age <= DAY)).sum().cast(pl.Int32).alias('p_f_1d'),
        contact.sum().cast(pl.Int32).alias('p_c_7d'),
        fav.sum().cast(pl.Int32).alias('p_f_7d'),
        view.sum().cast(pl.Int32).alias('p_v_7d'),
        pl.col('user').n_unique().cast(pl.Int32).alias('p_u_7d')
    )


def popularity(ev_t, act, T):
    e7 = ev_t.filter(pl.col('ts') >= T - 7 * DAY)
    e7 = e7.select('item', 'et', 'ts', 'user').join(act, on='item')
    pop = pop_counts(e7, T)
    c, f, v = pl.col('p_c_dec'), pl.col('p_f_dec'), pl.col('p_v_dec')
    pop = pop.with_columns((c * 4 + f + v * 0.2).alias('p_score'))
    rank = pl.col('p_score').rank('ordinal', descending=True)
    share = v / v.sum().over('mc', 'rg')
    return pop.with_columns(
        rank.over('mc', 'rg').cast(pl.Int32).alias('p_rk_grp'),
        rank.over('mc', 'rg', 'loc').cast(pl.Int32).alias('p_rk_loc'),
        pl.len().over('mc', 'rg').cast(pl.Int32).alias('g_nwarm'),
        share.cast(pl.Float32).alias('p_v_share_grp')
    )


def item_times(ev_t):
    return ev_t.group_by('item').agg(
        pl.col('ts').min().alias('it_first_ts'),
        pl.col('ts').max().alias('it_last_ts'),
        pl.len().cast(pl.Int32).alias('it_nev_all')
    )


def location_share(pop):
    gloc = pop.group_by('mc', 'rg', 'loc').agg(
        pl.col('p_v_dec').sum().alias('gl_v')
    )
    share = pl.col('gl_v') / pl.col('gl_v').sum().over('mc', 'rg')
    gloc = gloc.with_columns(share.cast(pl.Float32).alias('gl_share'))
    return gloc.drop('gl_v')


def streams(ev_t, items_t):
    e = ev_t.select('user', 'item', 'et', 'ts')
    known = items_t.filter((pl.col('mc') >= 0) & (pl.col('rg') >= 0))
    e = e.join(known.select('item', 'mc', 'rg'), on='item')
    e = e.sort(['user', 'mc', 'rg', 'ts'])
    item_changed = pl.col('item') != pl.col('item').shift(1)
    user_changed = pl.col('user') != pl.col('user').shift(1)
    run = (item_changed | user_changed).fill_null(True).cum_sum()
    e = e.with_columns(run.alias('run'))
    e = e.group_by('run', maintain_order=True).agg(
        pl.col('user').first(),
        pl.col('mc').first(),
        pl.col('rg').first(),
        pl.col('item').first(),
        pl.col('et').max(),
        pl.col('ts').max()
    )
    return e.drop('run')


def lag_pairs(e, k):
    shifted = []
    for col in ['user', 'mc', 'rg', 'item', 'et', 'ts']:
        shifted.append(pl.col(col).shift(-k).alias(col + '_b'))
    p = pl.concat([e, e.select(shifted)], how='horizontal')
    return p.filter(
        (pl.col('user') == pl.col('user_b'))
        & (pl.col('mc') == pl.col('mc_b'))
        & (pl.col('rg') == pl.col('rg_b'))
        & (pl.col('item') != pl.col('item_b'))
        & ((pl.col('ts_b') - pl.col('ts')) <= 72 * H)
    )


def both_ways(p, T):
    age = (T - pl.col('ts_b')).cast(pl.Float32)
    rec = (-age / (7.0 * DAY)).exp().alias('rec')
    rec1 = (-age / DAY).exp().alias('rec1')
    fwd = p.select(
        pl.col('item').alias('src'),
        pl.col('item_b').alias('dst'),
        pl.col('et_b').alias('et_d'),
        rec,
        rec1
    )
    bwd = p.select(
        pl.col('item_b').alias('src'),
        pl.col('item').alias('dst'),
        pl.col('et').alias('et_d'),
        rec,
        rec1
    )
    return pl.concat([fwd, bwd])


def lag_sums(pp, lag_w):
    et_d = pl.col('et_d')
    w_et = pl.when(et_d == 2).then(6.0)
    w_et = w_et.when(et_d == 1).then(3.0).otherwise(1.0)
    w_all = w_et * pl.col('rec')
    w_recent = w_et * pl.col('rec1')
    to_contact = (et_d == 2).cast(pl.Float32) * pl.col('rec')
    return pp.group_by('src', 'dst').agg(
        (w_all * lag_w).sum().cast(pl.Float32).alias('cv_all'),
        to_contact.sum().cast(pl.Float32).alias('cv_c'),
        (w_recent * lag_w).sum().cast(pl.Float32).alias('cv_r'),
        pl.len().cast(pl.Int32).alias('cv_n')
    )


def covis(e, items_t, src, T):
    act_dst = items_t.filter(pl.col('active'))
    act_dst = act_dst.select(pl.col('item').alias('dst'))
    parts = []
    for k in range(1, 31):
        pp = both_ways(lag_pairs(e, k), T)
        pp = pp.join(src, on='src', how='semi')
        pp = pp.join(act_dst, on='dst', how='semi')
        parts.append(lag_sums(pp, 1.0 / k ** 0.5))
    return pl.concat(parts).group_by('src', 'dst').agg(
        pl.col('cv_all').sum(),
        pl.col('cv_c').sum(),
        pl.col('cv_r').sum(),
        pl.col('cv_n').sum()
    )


def covis_table(ev_t, items_t, req, uh_all, ucont, T):
    hist_rank = pl.col('uh_last_ts').rank('ordinal', descending=True)
    uh_top = uh_all.filter(hist_rank.over('user', 'mc', 'rg') <= 31)
    c_top = ucont.sort('ts', descending=True)
    c_top = c_top.group_by('user', 'mc', 'rg', maintain_order=True).head(30)
    src = pl.concat([
        req.select(pl.col('anchor').alias('src')),
        uh_top.select(pl.col('item').alias('src')),
        c_top.select(pl.col('item').alias('src'))
    ]).unique()
    cv = covis(streams(ev_t, items_t), items_t, src, T)
    rank = pl.col('cv_all').rank('ordinal', descending=True).over('src')
    cv = cv.with_columns(rank.cast(pl.Int32).alias('cv_rk'))
    cv = cv.filter(pl.col('cv_rk') <= 300)
    share = pl.col('cv_all') / pl.col('cv_all').sum().over('src')
    return cv.with_columns(share.cast(pl.Float32).alias('cv_share'))


def svd_matrix(ev_t, items_t):
    known = items_t.filter((pl.col('mc') >= 0) & (pl.col('rg') >= 0))
    e = ev_t.select('user', 'item', 'et')
    e = e.join(known.select('item'), on='item', how='semi')
    et = pl.col('et')
    w = pl.when(et == 2).then(5.0).when(et == 1).then(3.0).otherwise(1.0)
    ui = e.group_by('user', 'item').agg(w.sum().alias('w'))
    users = ui.select('user').unique().sort('user')['user'].to_numpy()
    vocab = ui.select('item').unique().sort('item')['item'].to_numpy()
    rows = np.searchsorted(users, ui['user'].to_numpy())
    cols = np.searchsorted(vocab, ui['item'].to_numpy())
    n_u = np.bincount(cols, minlength=len(vocab)).astype('float64')
    idf = np.log((len(users) + 1) / (n_u + 1)).astype('float32')
    val = np.log1p(ui['w'].to_numpy()).astype('float32') * idf[cols]
    shape = (len(users), len(vocab))
    x = sp.csr_matrix((val, (rows, cols)), shape=shape, dtype='float32')
    return x, users, vocab


def train_svd(ev_t, items_t):
    x, users, vocab = svd_matrix(ev_t, items_t)
    u, s, vt = randomized_svd(x, n_components=48, n_iter=2, random_state=0)
    sq = np.sqrt(s).astype('float32')
    user_vec = (u * sq).astype('float32')
    item_vec = (vt.T * sq).astype('float32')
    return users, user_vec, vocab, item_vec


def source_uh(r, uh_all):
    uh = r.join(uh_all, on=['user', 'mc', 'rg'])
    uh = uh.filter(pl.col('item') != pl.col('anchor'))
    rank = pl.col('uh_last_ts').rank('ordinal', descending=True).over('rid')
    uh = uh.with_columns(rank.cast(pl.Int32).alias('uh_rk'))
    return uh.filter(pl.col('uh_rk') <= 300)


def source_cv(r, uh, cv):
    anchors = r.select(
        'rid',
        pl.col('anchor').alias('src'),
        pl.lit(1.0, dtype=pl.Float32).alias('sw'),
        pl.lit(True).alias('is_a')
    )
    hist = uh.filter(pl.col('uh_rk') <= 30).select(
        'rid',
        pl.col('item').alias('src'),
        (0.5 / pl.col('uh_rk').cast(pl.Float32)).alias('sw'),
        pl.lit(False).alias('is_a')
    )
    pairs = pl.concat([
        anchors.join(cv.filter(pl.col('cv_rk') <= 300), on='src'),
        hist.join(cv.filter(pl.col('cv_rk') <= 100), on='src')
    ])
    return cv_features(pairs, r)


def cv_features(pairs, r):
    sw, a = pl.col('sw'), pl.col('is_a')
    cv_all, cv_c = pl.col('cv_all'), pl.col('cv_c')
    cv_r, share = pl.col('cv_r'), pl.col('cv_share')
    cvf = pairs.group_by('rid', pl.col('dst').alias('item')).agg(
        (sw * cv_all).sum().cast(pl.Float32).alias('cvs_all'),
        (sw * cv_c).sum().cast(pl.Float32).alias('cvs_c'),
        (sw * share).sum().cast(pl.Float32).alias('cvs_share'),
        (sw * cv_r).sum().cast(pl.Float32).alias('cvs_r'),
        cv_r.filter(a).sum().cast(pl.Float32).alias('cva_r'),
        cv_all.filter(a).sum().cast(pl.Float32).alias('cva_all'),
        cv_c.filter(a).sum().cast(pl.Float32).alias('cva_c'),
        pl.col('cv_n').filter(a).sum().cast(pl.Int32).alias('cva_n'),
        share.filter(a).sum().cast(pl.Float32).alias('cva_share'),
        pl.col('cv_rk').filter(a).min().cast(pl.Int32).alias('cva_rk'),
        pl.col('cv_rk').filter(~a).min().cast(pl.Int32).alias('cvh_rk'),
        (~a).sum().cast(pl.Int16).alias('cvh_nsrc')
    )
    cvf = cvf.join(r.select('rid', 'anchor'), on='rid')
    return cvf.filter(pl.col('item') != pl.col('anchor')).drop('anchor')


def contact_seeds(r, ucont, T):
    seeds = r.select('rid', 'user', 'mc', 'rg')
    seeds = seeds.join(ucont.rename({'item': 's'}), on=['user', 'mc', 'rg'])
    seeds = seeds.group_by('rid', 'user', 'mc', 'rg', 's').agg(
        pl.col('ts').max()
    )
    rank = pl.col('ts').rank('ordinal', descending=True).over('rid')
    seeds = seeds.with_columns(rank.alias('_r')).filter(pl.col('_r') <= 30)
    age = (T - pl.col('ts')).cast(pl.Float32)
    return seeds.with_columns((-age / (7 * DAY)).exp().alias('w_s'))


def source_cvc(seeds, cv):
    src = seeds.select('rid', pl.col('s').alias('src'), 'w_s')
    src = src.join(cv.filter(pl.col('cv_rk') <= 50), on='src')
    w_s = pl.col('w_s')
    return src.group_by('rid', pl.col('dst').alias('item')).agg(
        (w_s * pl.col('cv_all')).sum().cast(pl.Float32).alias('cvc_all'),
        (w_s * pl.col('cv_share')).sum().cast(pl.Float32).alias('cvc_share')
    )


def top_by(t, col, n):
    rank = pl.col(col).rank('ordinal', descending=True).over('rid')
    top = t.with_columns(rank.alias('_r')).filter(pl.col('_r') <= n)
    return top.select('rid', 'item')


def source_ccf(seeds, c_all, act):
    c_by_item, c_by_user = co_contacts(c_all)
    co = seeds.select('rid', 'user', 'mc', 'rg', 's', 'w_s')
    co = co.join(c_by_item, on='s')
    co = co.filter(pl.col('u2') != pl.col('user'))
    co = co.join(c_by_user, on=['u2', 'mc', 'rg'])
    co = co.filter(pl.col('cc_item') != pl.col('s'))
    weight = pl.col('w_s') / (1 + pl.col('n_ug').cast(pl.Float32)).log(2)
    ccf = co.group_by('rid', pl.col('cc_item').alias('item')).agg(
        weight.sum().cast(pl.Float32).alias('ccf_cc'),
        pl.col('u2').n_unique().cast(pl.Int32).alias('ccf_nu')
    )
    return ccf.join(act.select('item'), on='item', how='semi')


def source_pop_grp(r, pop):
    top = pop.filter(pl.col('p_rk_grp') <= 100)
    c = r.select('rid', 'mc', 'rg')
    c = c.join(top.select('item', 'mc', 'rg'), on=['mc', 'rg'])
    return c.select('rid', 'item')


def source_pop_uloc(r, ul, pop):
    top_loc = ul.filter(pl.col('ul_rank') <= 3)
    c = r.select('rid', 'user', 'mc', 'rg')
    c = c.join(top_loc, on=['user', 'mc', 'rg'])
    p = pop.select('item', 'mc', 'rg', 'loc', 'p_score')
    c = c.join(p, on=['mc', 'rg', 'loc'])
    score = pl.col('ul_share') * pl.col('p_score')
    rank = score.rank('ordinal', descending=True).over('rid')
    c = c.with_columns(rank.alias('_r')).filter(pl.col('_r') <= 100)
    return c.select('rid', 'item')


def source_pop_aloc(r, pop):
    top = pop.filter(pl.col('p_rk_loc') <= 50)
    top = top.select('item', 'mc', 'rg', 'loc')
    c = r.select('rid', 'mc', 'rg', pl.col('aloc').alias('loc'))
    c = c.join(top, on=['mc', 'rg', 'loc'])
    return c.select('rid', 'item')


def candidate_pool(r, uh, cvf, cvc, ccf, pop, ul, cb):
    c = pl.concat([
        uh.select('rid', 'item'),
        cvf.select('rid', 'item'),
        source_pop_grp(r, pop),
        source_pop_uloc(r, ul, pop),
        source_pop_aloc(r, pop),
        top_by(cvc, 'cvc_all', 100),
        top_by(ccf, 'ccf_cc', 50)
    ]).unique()
    c = c.join(r.select('rid', 'user', 'anchor'), on='rid')
    c = c.filter(pl.col('item') != pl.col('anchor'))
    c = c.join(cb, on=['user', 'item'], how='anti')
    return c.drop('user', 'anchor')


def passed_over(r, uh, ucont):
    cols = ['user', 'mc', 'rg']
    contacts = ucont.select(cols + [pl.col('ts').alias('t_c')])
    contacts = r.select(['rid'] + cols).join(contacts, on=cols)
    seen = uh.select('rid', 'item', 'uh_last_ts')
    seen = seen.join(contacts.select('rid', 't_c'), on='rid')
    seen = seen.filter(pl.col('t_c') > pl.col('uh_last_ts'))
    return seen.group_by('rid', 'item').agg(
        pl.len().cast(pl.Int32).alias('uh_nc_after')
    )


uh_cols = [
    'uh_nview', 'uh_nfav', 'uh_last_ts', 'uh_first_ts', 'uh_last_fav_ts',
    'uh_ndays', 'uh_n6h', 'uh_n24h', 'uh_rk'
]


def add_sources(c, r, uh, cvf, cvc, ccf, ucont):
    pair = ['rid', 'item']
    f = c.join(r, on='rid')
    f = f.join(uh.select(pair + uh_cols), on=pair, how='left')
    f = f.join(cvf, on=pair, how='left')
    f = f.join(cvc, on=pair, how='left')
    f = f.join(ccf, on=pair, how='left')
    f = f.join(passed_over(r, uh, ucont), on=pair, how='left')
    after = pl.col('uh_nc_after').fill_null(0)
    seen = pl.col('uh_nview').is_not_null()
    after = pl.when(seen).then(after).otherwise(None)
    return f.with_columns(after.alias('uh_nc_after'))


def join_tables(f, ugc, crate, iloc, pop, iage, ustat, ug, ul, gloc):
    group = ['user', 'mc', 'rg']
    f = f.join(ugc, on=group, how='left')
    f = f.join(crate, on='item', how='left')
    f = f.join(iloc, on='item', how='left')
    f = f.join(pop.drop('mc', 'rg', 'loc'), on='item', how='left')
    f = f.join(iage, on='item', how='left')
    f = f.join(ustat, on='user', how='left')
    f = f.join(ug, on=group, how='left')
    anchor_pop = pop.select(
        pl.col('item').alias('anchor'),
        pl.col('p_v_dec').alias('a_p_v_dec'),
        pl.col('p_c_dec').alias('a_p_c_dec'),
        pl.col('p_u_7d').alias('a_p_u_7d')
    )
    f = f.join(anchor_pop, on='anchor', how='left')
    anchor_age = iage.select(
        pl.col('item').alias('anchor'),
        pl.col('it_first_ts').alias('a_first_ts')
    )
    f = f.join(anchor_age, on='anchor', how='left')
    ul_cols = ul.select('user', 'mc', 'rg', 'loc', 'ul_share', 'ul_rank')
    f = f.join(ul_cols, on=['user', 'mc', 'rg', 'loc'], how='left')
    return f.join(gloc, on=['mc', 'rg', 'loc'], how='left')


def add_derived(f, T):
    conv = (pl.col('p_c_7d') + 0.1) / (pl.col('p_v_7d') + 1)
    favr = (pl.col('p_f_7d') + 0.1) / (pl.col('p_v_7d') + 1)
    rel = pl.col('p_v_dec') / (pl.col('a_p_v_dec') + 0.1)
    age_vs_anchor = pl.col('it_first_ts') - pl.col('a_first_ts')
    return f.with_columns(
        (pl.col('loc') == pl.col('aloc')).cast(pl.Int8).alias('same_loc'),
        (T - pl.col('uh_last_ts')).alias('uh_dt_last'),
        (T - pl.col('uh_first_ts')).alias('uh_dt_first'),
        (T - pl.col('uh_last_fav_ts')).alias('uh_dt_fav'),
        (pl.col('ats') - pl.col('uh_last_ts')).alias('uh_dt_anchor'),
        (T - pl.col('ats')).alias('rq_dt_anchor'),
        (T - pl.col('it_first_ts')).alias('it_age'),
        (T - pl.col('it_last_ts')).alias('it_dt_last'),
        conv.cast(pl.Float32).alias('p_conv'),
        favr.cast(pl.Float32).alias('p_favr'),
        rel.cast(pl.Float32).alias('p_v_rel_anchor'),
        age_vs_anchor.alias('it_age_vs_anchor')
    )


def rank_desc(col):
    rank = pl.col(col).fill_null(0).rank('ordinal', descending=True)
    return rank.over('rid').cast(pl.Int32)


def add_ranks(f):
    cvs_all_norm = pl.col('cvs_all') / pl.col('cvs_all').max().over('rid')
    p_v_norm = pl.col('p_v_dec') / pl.col('p_v_dec').max().over('rid')
    cvs_r_norm = pl.col('cvs_r') / pl.col('cvs_r').max().over('rid')
    fresh = pl.col('it_age').fill_null(10 ** 9).rank('ordinal').over('rid')
    n_uh = pl.col('uh_nview').is_not_null().sum().over('rid')
    f = f.with_columns(
        rank_desc('cvs_all').alias('rk_cvs_all'),
        rank_desc('cvs_c').alias('rk_cvs_c'),
        rank_desc('p_score').alias('rk_pop'),
        cvs_all_norm.cast(pl.Float32).alias('cvs_all_norm'),
        p_v_norm.cast(pl.Float32).alias('p_v_norm'),
        pl.len().over('rid').cast(pl.Int32).alias('rq_ncands'),
        fresh.cast(pl.Int32).alias('rk_fresh'),
        rank_desc('p_v_6h').alias('rk_pv6h'),
        rank_desc('p_c_dec').alias('rk_pc'),
        rank_desc('cva_all').alias('rk_cva'),
        rank_desc('cvs_r').alias('rk_cvs_r'),
        cvs_r_norm.cast(pl.Float32).alias('cvs_r_norm'),
        n_uh.cast(pl.Int32).alias('rq_nuh')
    )
    times = ['uh_last_ts', 'uh_first_ts', 'uh_last_fav_ts', 'it_first_ts']
    return f.drop(times + ['it_last_ts', 'ats', 'a_first_ts'])


def add_shared(f, ev_t, evu, e, act, ucont, pop, ul, T):
    ugc = contact_recency(ucont, T)
    crate = contact_rate(ev_t, act)
    iloc = act.select('item', 'loc')
    iage = item_times(ev_t)
    ustat = user_table(evu, T)
    ug = group_table(e, T)
    gloc = location_share(pop)
    f = join_tables(f, ugc, crate, iloc, pop, iage, ustat, ug, ul, gloc)
    f = add_derived(f, T)
    return add_ranks(f)


def lookup(keys, x):
    pos = np.clip(np.searchsorted(keys, x), 0, len(keys) - 1)
    return pos, keys[pos] == x


def svd_profile(rq, uh_src, item_unit, svd_items):
    anchors = rq.select(
        'rid',
        pl.col('anchor').alias('src'),
        pl.lit(1.0, dtype=pl.Float32).alias('sw')
    )
    hist = uh_src.select('rid', 'src', pl.col('sw').cast(pl.Float32))
    srcs = pl.concat([anchors, hist])
    pos, found = lookup(svd_items, srcs['src'].to_numpy())
    srcs = srcs.with_columns(pl.Series('p', pos)).filter(pl.Series(found))
    rids = rq['rid'].sort().to_numpy()
    rows = np.searchsorted(rids, srcs['rid'].to_numpy())
    prof = np.zeros((len(rids), item_unit.shape[1]), dtype='float32')
    w = srcs['sw'].to_numpy()[:, None]
    weighted = item_unit[srcs['p'].to_numpy()] * w
    np.add.at(prof, rows, weighted)
    prof /= np.maximum(np.linalg.norm(prof, axis=1, keepdims=True), 1e-9)
    return rids, prof


def svd_features(keys, uh_src, svd_users, user_vec, svd_items, item_vec):
    norm = np.linalg.norm(item_vec, axis=1, keepdims=True)
    item_unit = item_vec / np.maximum(norm, 1e-9)
    ci, c_ok = lookup(svd_items, keys['item'].to_numpy())
    ai, a_ok = lookup(svd_items, keys['anchor'].to_numpy())
    ui, u_ok = lookup(svd_users, keys['user'].to_numpy())
    s_ui = np.einsum('ij,ij->i', user_vec[ui], item_vec[ci])
    s_ai = np.einsum('ij,ij->i', item_unit[ai], item_unit[ci])
    rq = keys.select('rid', 'anchor').unique()
    rids, prof = svd_profile(rq, uh_src, item_unit, svd_items)
    rows = np.searchsorted(rids, keys['rid'].to_numpy())
    s_hi = np.einsum('ij,ij->i', prof[rows], item_unit[ci])
    s_ui = np.where(c_ok & u_ok, s_ui, np.nan).astype('float32')
    s_ai = np.where(c_ok & a_ok, s_ai, np.nan).astype('float32')
    s_hi = np.where(c_ok, s_hi, np.nan).astype('float32')
    return keys.select('rid', 'item').with_columns(
        pl.Series('s_ui', s_ui),
        pl.Series('s_ai', s_ai),
        pl.Series('s_hi', s_hi)
    )


def svd_ranks(s):
    for name in ['s_ui', 's_hi', 's_ai']:
        rank = pl.col(name).fill_nan(None).rank('ordinal', descending=True)
        rank = rank.over('rid').cast(pl.Int32)
        s = s.with_columns(rank.alias('rk_' + name))
    return s


def add_svd(f, uh, ev_t, items_t):
    svd_users, user_vec, svd_items, item_vec = train_svd(ev_t, items_t)
    uh_src = uh.filter(pl.col('uh_rk') <= 30).select(
        'rid',
        pl.col('item').alias('src'),
        (0.5 / pl.col('uh_rk').cast(pl.Float32)).alias('sw')
    )
    keys = f.select('rid', 'item', 'anchor', 'user')
    s = svd_features(keys, uh_src, svd_users, user_vec, svd_items, item_vec)
    s = svd_ranks(s)
    return f.join(s, on=['rid', 'item'], how='left')


def pool_table(ev, items_t, req, T):
    act = known_items(items_t)
    users = req.select('user').unique()
    ev_t = recent_events(ev, T)
    evu = ev_t.join(users, on='user', how='semi')
    e = evu.join(act, on='item')
    uh_all = user_item_table(e, T)
    c_all = group_contacts(ev_t, items_t)
    ucont = user_contacts(c_all, users)
    cv = covis_table(ev_t, items_t, req, uh_all, ucont, T)
    pop = popularity(ev_t, act, T)
    ul = location_table(e, T)
    cb = contacted_before(ev, users, T)
    r = req.select('rid', 'user', 'anchor', 'ats', 'mc', 'rg', 'aloc')
    uh = source_uh(r, uh_all)
    cvf = source_cv(r, uh, cv)
    seeds = contact_seeds(r, ucont, T)
    cvc = source_cvc(seeds, cv)
    ccf = source_ccf(seeds, c_all, act)
    c = candidate_pool(r, uh, cvf, cvc, ccf, pop, ul, cb)
    f = add_sources(c, r, uh, cvf, cvc, ccf, ucont)
    f = add_shared(f, ev_t, evu, e, act, ucont, pop, ul, T)
    return add_svd(f, uh, ev_t, items_t)


def add_labels(f, targets):
    y = targets.select('rid', 'item').unique()
    y = y.with_columns(pl.lit(1, dtype=pl.Int8).alias('y'))
    f = f.join(y, on=['rid', 'item'], how='left')
    return f.with_columns(pl.col('y').fill_null(0))


def build_fold(ev, items, k):
    T = -k * DAY
    items_t = active_items(ev, items, T)
    req = make_requests(ev, items_t, T)
    targets = make_targets(ev, items_t, req, T)
    req = req.join(targets.select('rid').unique(), on='rid', how='semi')
    req.write_parquet(f'{FOLDS}/req_{k}.parquet')
    targets.write_parquet(f'{FOLDS}/targets_{k}.parquet')
    fold = add_labels(pool_table(ev, items_t, req, T), targets)
    fold.write_parquet(f'{FOLDS}/fold_{k}.parquet')


sc_names = [
    'xmc', 'xmcall', 'xgrp', 'xoth', 'xmc24h', 'xmcc', 'x2hop', 'cva', 'ucf'
]
pop_names = [
    'pop_loc_v1d', 'pop_loc_ps', 'pop_grp_ps', 'pop_loc_fresh',
    'pop_grp_fresh', 'pop_loc_fhot', 'pop_uloc_ps', 'pop_uloc_fresh'
]
win_names = ['1h', '6h', '1d', '3d', '7d', '21d']


stat_names = [
    'v_1h', 'f_1h', 'c_1h', 'v_6h', 'f_6h', 'c_6h', 'v_1d', 'f_1d', 'c_1d',
    'v_3d', 'f_3d', 'c_3d', 'v_7d', 'f_7d', 'c_7d', 'v_21d', 'f_21d',
    'c_21d', 'v_p6h', 'v_p1d', 'v_dec1', 'c_dec1', 'f_dec1', 'u_6h', 'u_1d',
    'u_3d', 'u_7d', 'u_21d', 'uc_21d', 'i_n'
]


item_cols = ['z_' + name for name in stat_names]
item_cols += ['z_age', 'z_last', 'z_conv', 'z_n_gl', 'z_n_grp']


z_cols = [
    'z_r_xmc', 'z_s_xmc', 'z_raw_xmc', 'z_r_xmcall', 'z_s_xmcall',
    'z_r_xgrp', 'z_s_xgrp', 'z_raw_xgrp', 'z_r_xoth', 'z_s_xoth',
    'z_r_xmc24h', 'z_s_xmc24h', 'z_r_xmcc', 'z_s_xmcc', 'z_r_x2hop',
    'z_s_x2hop', 'z_r_cva', 'z_s_cva', 'z_r_ucf', 'z_s_ucf'
]
z_cols += ['z_r_' + name for name in pop_names]
z_cols += [
    'z_nsrc', 'z_npop', 'z_uh_rk', 'z_ui_n', 'z_ui_nv', 'z_ui_nf',
    'z_ui_dt_last', 'z_ui_dt_first', 'z_ui_dt_fav'
]
z_cols += ['z_' + name for name in stat_names]
z_cols += [
    'z_age', 'z_last', 'z_conv', 'z_n_gl', 'z_n_grp', 'z_dt_anchor',
    'z_nsrc_mc', 'z_nsrc_grp', 'z_nsrc_oth', 'z_ul_share', 'z_same_loc',
    'z_n_uh', 'z_n_rows'
]


def csr_ptr(groups, n):
    ptr = np.zeros(n + 1, 'int64')
    ptr[1:] = np.cumsum(np.bincount(groups, minlength=n))
    return ptr


@njit
def select_topk(vals, idxs, m, top_k, out_i, out_s):
    if m > top_k:
        kth = np.partition(vals[:m].copy(), m - top_k)[m - top_k]
        sel_v = np.empty(top_k, np.float32)
        sel_i = np.empty(top_k, np.int32)
        c = 0
        for i in range(m):
            if vals[i] > kth and c < top_k:
                sel_v[c] = vals[i]
                sel_i[c] = idxs[i]
                c += 1
        for i in range(m):
            if c >= top_k:
                break
            if vals[i] == kth:
                sel_v[c] = vals[i]
                sel_i[c] = idxs[i]
                c += 1
        order = np.argsort(-sel_v[:c])
        for j in range(c):
            out_i[j] = sel_i[order[j]]
            out_s[j] = sel_v[order[j]]
    else:
        order = np.argsort(-vals[:m])
        for j in range(m):
            out_i[j] = idxs[order[j]]
            out_s[j] = vals[order[j]]


@njit(parallel=True)
def cf_kernel(rq_user, rq_gid, ex_ptr, ex_idx, s_ptr, s_item, s_w,
              i2r_ptr, i2r_row, r2i_ptr, r2i_item, row_user, row_w,
              it_ok, it_gid, tb, decay, norm, top_k, max_rows):
    nq = len(rq_user)
    n_items = len(it_ok)
    top_i = np.full((nq, top_k), -1, np.int32)
    top_s = np.zeros((nq, top_k), np.float32)
    for t in prange(THREADS):
        acc = np.zeros(n_items, np.float32)
        mark = np.full(n_items, -1, np.int32)
        exm = np.full(n_items, -1, np.int32)
        touched = np.empty(n_items, np.int32)
        vals = np.empty(n_items, np.float32)
        idxs = np.empty(n_items, np.int32)
        for q in range(t, nq, THREADS):
            nt = 0
            for a in range(s_ptr[q], s_ptr[q + 1]):
                s = s_item[a]
                start = i2r_ptr[s]
                end = min(i2r_ptr[s + 1], start + max_rows)
                for b in range(start, end):
                    r = i2r_row[b]
                    if row_user[r] == rq_user[q]:
                        continue
                    w = s_w[a] * row_w[r]
                    for c in range(r2i_ptr[r], r2i_ptr[r + 1]):
                        d = r2i_item[c]
                        if d == s:
                            continue
                        if mark[d] != q:
                            mark[d] = q
                            acc[d] = 0.0
                            touched[nt] = d
                            nt += 1
                        acc[d] += w * decay[c]
            for a in range(ex_ptr[q], ex_ptr[q + 1]):
                exm[ex_idx[a]] = q
            m = 0
            for i in range(nt):
                d = touched[i]
                ok = it_ok[d] and exm[d] != q and acc[d] > 0
                ok = ok and it_gid[d] == rq_gid[q]
                if ok:
                    vals[m] = acc[d] * norm[d] + tb[d]
                    idxs[m] = d
                    m += 1
            select_topk(vals, idxs, m, top_k, top_i[q], top_s[q])
    return top_i, top_s


@njit(parallel=True)
def xcf_kernel(rq_user, rq_gid, ex_ptr, ex_idx, s_ptr, s_item, s_w,
               i2r_ptr, i2r_row, r2i_ptr, r2i_item, row_user, row_gid,
               urow, ufirst, user_w, it_ok, tb, decay, norm, top_k):
    nq = len(rq_user)
    n_items = len(it_ok)
    top_i = np.full((nq, top_k), -1, np.int32)
    top_s = np.zeros((nq, top_k), np.float32)
    for t in prange(THREADS):
        acc = np.zeros(n_items, np.float32)
        mark = np.full(n_items, -1, np.int32)
        exm = np.full(n_items, -1, np.int32)
        touched = np.empty(n_items, np.int32)
        vals = np.empty(n_items, np.float32)
        idxs = np.empty(n_items, np.int32)
        for q in range(t, nq, THREADS):
            nt = 0
            for a in range(s_ptr[q], s_ptr[q + 1]):
                s = s_item[a]
                start = i2r_ptr[s]
                end = min(i2r_ptr[s + 1], start + 1000)
                for b in range(start, end):
                    if row_user[i2r_row[b]] == rq_user[q]:
                        continue
                    u2 = urow[i2r_row[b]]
                    w = s_w[a] * user_w[u2]
                    for r in range(ufirst[u2], ufirst[u2 + 1]):
                        if row_gid[r] != rq_gid[q]:
                            continue
                        for c in range(r2i_ptr[r], r2i_ptr[r + 1]):
                            d = r2i_item[c]
                            if d == s:
                                continue
                            if mark[d] != q:
                                mark[d] = q
                                acc[d] = 0.0
                                touched[nt] = d
                                nt += 1
                            acc[d] += w * decay[c]
            for a in range(ex_ptr[q], ex_ptr[q + 1]):
                exm[ex_idx[a]] = q
            m = 0
            for i in range(nt):
                d = touched[i]
                ok = it_ok[d] and exm[d] != q and acc[d] > 0
                if ok:
                    vals[m] = acc[d] * norm[d] + tb[d]
                    idxs[m] = d
                    m += 1
            select_topk(vals, idxs, m, top_k, top_i[q], top_s[q])
    return top_i, top_s


@njit
def stream_similarity(q, user, s_ptr, s_item, s_w, i2r_ptr, i2r_row,
                      row_user, sim, rmark, rt):
    nrt = 0
    for a in range(s_ptr[q], s_ptr[q + 1]):
        s = s_item[a]
        start = i2r_ptr[s]
        end = min(i2r_ptr[s + 1], start + 1000)
        for b in range(start, end):
            r = i2r_row[b]
            if row_user[r] == user:
                continue
            if rmark[r] != q:
                if nrt >= 2_000_000:
                    continue
                rmark[r] = q
                sim[r] = 0.0
                rt[nrt] = r
                nrt += 1
            sim[r] += s_w[a]
    return nrt


@njit(parallel=True)
def ucf_kernel(rq_user, rq_gid, ex_ptr, ex_idx, s_ptr, s_item, s_w,
               i2r_ptr, i2r_row, r2i_ptr, r2i_item, row_user, row_len,
               it_ok, it_gid, tb, decay, norm, sim_pow, len_beta):
    nq = len(rq_user)
    n_items = len(it_ok)
    top_i = np.full((nq, 300), -1, np.int32)
    top_s = np.zeros((nq, 300), np.float32)
    for t in prange(THREADS):
        acc = np.zeros(n_items, np.float32)
        mark = np.full(n_items, -1, np.int32)
        exm = np.full(n_items, -1, np.int32)
        touched = np.empty(n_items, np.int32)
        vals = np.empty(n_items, np.float32)
        idxs = np.empty(n_items, np.int32)
        sim = np.zeros(len(row_user), np.float32)
        rmark = np.full(len(row_user), -1, np.int32)
        rt = np.empty(2_000_000, np.int32)
        for q in range(t, nq, THREADS):
            nrt = stream_similarity(
                q,
                rq_user[q],
                s_ptr,
                s_item,
                s_w,
                i2r_ptr,
                i2r_row,
                row_user,
                sim,
                rmark,
                rt
            )
            sv = np.empty(nrt, np.float32)
            for i in range(nrt):
                sv[i] = sim[rt[i]] / (row_len[rt[i]] ** len_beta)
            thr = -1.0
            if nrt > 1000:
                thr = np.partition(sv.copy(), nrt - 1000)[nrt - 1000]
            nt = 0
            for i in range(nrt):
                if sv[i] < thr:
                    continue
                w = sv[i] ** sim_pow
                r = rt[i]
                for c in range(r2i_ptr[r], r2i_ptr[r + 1]):
                    d = r2i_item[c]
                    if mark[d] != q:
                        mark[d] = q
                        acc[d] = 0.0
                        touched[nt] = d
                        nt += 1
                    acc[d] += w * decay[c]
            for a in range(ex_ptr[q], ex_ptr[q + 1]):
                exm[ex_idx[a]] = q
            m = 0
            for i in range(nt):
                d = touched[i]
                ok = it_ok[d] and exm[d] != q and acc[d] > 0
                ok = ok and it_gid[d] == rq_gid[q]
                if ok:
                    vals[m] = acc[d] * norm[d] + tb[d]
                    idxs[m] = d
                    m += 1
            select_topk(vals, idxs, m, 300, top_i[q], top_s[q])
    return top_i, top_s


@njit
def window_counts(ii, et, ts, dec, T, n_items):
    W = np.array(
        [3600, 6 * 3600, 86400, 3 * 86400, 7 * 86400, 21 * 86400],
        np.int64
    )
    cnt = np.zeros((n_items, 18), np.int32)
    vp6 = np.zeros(n_items, np.int32)
    vp1 = np.zeros(n_items, np.int32)
    i_last = np.full(n_items, -2 ** 31, np.int32)
    decs = np.zeros((n_items, 3), np.float64)
    for k in range(len(ii)):
        i = ii[k]
        e = et[k]
        age = T - ts[k]
        for w in range(6):
            if age <= W[w]:
                cnt[i, w * 3 + e] += 1
        if e == 0:
            if age > 6 * 3600 and age <= 12 * 3600:
                vp6[i] += 1
            if age > 86400 and age <= 2 * 86400:
                vp1[i] += 1
        if ts[k] > i_last[i]:
            i_last[i] = ts[k]
        decs[i, e] += dec[k]
    return cnt, vp6, vp1, i_last, decs


@njit
def user_counts(i2r_ptr, i2r_ts, i2r_et, T, n_items):
    out = np.zeros((n_items, 6), np.int32)
    for i in range(n_items):
        for b in range(i2r_ptr[i], i2r_ptr[i + 1]):
            t = i2r_ts[b]
            if t >= T - 6 * 3600:
                out[i, 0] += 1
            if t >= T - 86400:
                out[i, 1] += 1
            if t >= T - 3 * 86400:
                out[i, 2] += 1
            if t >= T - 7 * 86400:
                out[i, 3] += 1
            out[i, 4] += 1
            if i2r_et[b] == 2:
                out[i, 5] += 1
    return out


@njit
def gather_events(users, u_ptr, e_item, e_ts, e_et):
    n = 0
    for u in users:
        if u + 1 < len(u_ptr):
            n += u_ptr[u + 1] - u_ptr[u]
    ou = np.empty(n, np.int32)
    oi = np.empty(n, np.int32)
    ot = np.empty(n, np.int32)
    oe = np.empty(n, np.int8)
    p = 0
    for u in users:
        if u + 1 >= len(u_ptr):
            continue
        for k in range(u_ptr[u], u_ptr[u + 1]):
            ou[p] = u
            oi[p] = e_item[k]
            ot[p] = e_ts[k]
            oe[p] = e_et[k]
            p += 1
    return ou, oi, ot, oe


def catalog_z(items, ev_z, T):
    mc = items['mc'].to_numpy().astype('int32')
    rg = items['rg'].to_numpy().astype('int32')
    act = items['active'].to_numpy().astype('bool')
    if T < 0:
        recent = ev_z.filter(pl.col('ts') >= T - 2 * DAY)['item'].unique()
        act[recent.to_numpy()] = True
    return pl.DataFrame({
        'gid': (mc * 100 + rg).astype('int32'),
        'loc': items['loc'].to_numpy().astype('int32'),
        'valid': (mc >= 0) & (rg >= 0),
        'active': act
    })


def window_z(ev_z, cat_z, T):
    ev21 = ev_z.filter(pl.col('ts') >= T - 21 * DAY)
    valid = cat_z['valid'].to_numpy()
    return ev21.filter(pl.Series(valid[ev21['item'].to_numpy()]))


def item_index(ev21, cat_z):
    items_loc = np.sort(ev21['item'].unique().to_numpy()).astype('int32')
    return pl.DataFrame({
        'item': items_loc,
        'gid': cat_z['gid'].to_numpy()[items_loc],
        'loc': cat_z['loc'].to_numpy()[items_loc],
        'ok': cat_z['active'].to_numpy()[items_loc]
    })


def add_ii(cat_z, idx):
    ii = np.full(cat_z.height, -1, 'int32')
    ii[idx['item'].to_numpy()] = np.arange(idx.height, dtype='int32')
    return cat_z.with_columns(pl.Series('ii', ii))


def row_ids(en):
    user = en['user'].to_numpy()
    gid = en['gid'].to_numpy()
    change = np.empty(len(user), 'bool')
    change[0] = True
    change[1:] = (user[1:] != user[:-1]) | (gid[1:] != gid[:-1])
    return (np.cumsum(change) - 1).astype('int32')


def stream_entries(ev21, cat_z):
    ui = ev21.group_by('user', 'item').agg(
        pl.col('ts').max(),
        pl.col('et').max()
    )
    ids = ui['item'].to_numpy()
    en = pl.DataFrame({
        'user': ui['user'],
        'gid': cat_z['gid'].to_numpy()[ids],
        'ii': cat_z['ii'].to_numpy()[ids],
        'ts': ui['ts'],
        'et': ui['et']
    })
    order = ['user', 'gid', 'ts', 'ii']
    en = en.sort(order, descending=[False, False, True, False])
    return en.with_columns(pl.Series('row', row_ids(en)))


def stream_rows(en):
    row = en['row'].to_numpy()
    row_len = np.bincount(row).astype('int32')
    start = csr_ptr(row, len(row_len))[:-1]
    user = en['user'].to_numpy()[start]
    new_user = np.concatenate([[True], user[1:] != user[:-1]])
    urow = (np.cumsum(new_user) - 1).astype('int32')
    ulen = np.add.reduceat(row_len, np.flatnonzero(new_user))
    ulen = ulen.astype('int32')
    user_w = (1 / np.log2(2 + ulen.astype('float32'))).astype('float32')
    row_w = (1 / np.log2(2 + row_len.astype('float32'))).astype('float32')
    return pl.DataFrame({
        'user': user,
        'gid': en['gid'].to_numpy()[start],
        'len': row_len,
        'w': row_w,
        'urow': urow,
        'uw': user_w[urow]
    })


def row_items(en, rows, T):
    row = en['row'].to_numpy()
    start = csr_ptr(row, rows.height)[:-1]
    keep = (np.arange(len(row)) - start[row]) < 300
    r2i = en.filter(pl.Series(keep)).select('row', 'ii', 'ts', 'et')
    age = (T - r2i['ts'].to_numpy()).astype('float32')
    dec7 = np.exp(-age / (7 * DAY)).astype('float32')
    is_c = (r2i['et'].to_numpy() == 2).astype('float32')
    return r2i.select('row', 'ii').with_columns(
        pl.Series('dec3', np.exp(-age / (3 * DAY)).astype('float32')),
        pl.Series('dec7', dec7),
        pl.Series('dec7c', (is_c * dec7).astype('float32'))
    )


def item_rows(en):
    i2r = en.select('ii', 'row', 'ts', 'et')
    order = ['ii', 'ts', 'row']
    return i2r.sort(order, descending=[False, True, False])


def add_windows(st, cnt):
    for w in range(6):
        st = st.with_columns(
            pl.Series('v_' + win_names[w], cnt[:, w * 3]),
            pl.Series('f_' + win_names[w], cnt[:, w * 3 + 1]),
            pl.Series('c_' + win_names[w], cnt[:, w * 3 + 2])
        )
    return st


def window_stats(idx, ev21, cat_z, T):
    age = (T - pl.col('ts')).cast(pl.Float32)
    dec = ev21.select((-age / DAY).exp().alias('d'))['d'].to_numpy()
    ii = cat_z['ii'].to_numpy()[ev21['item'].to_numpy()]
    cnt, vp6, vp1, i_last, decs = window_counts(
        ii,
        ev21['et'].to_numpy(),
        ev21['ts'].to_numpy(),
        dec,
        T,
        idx.height
    )
    st = idx.with_columns(
        pl.Series('v_p6h', vp6),
        pl.Series('v_p1d', vp1),
        pl.Series('i_last', i_last),
        pl.Series('v_dec1', decs[:, 0].astype('float32')),
        pl.Series('c_dec1', decs[:, 2].astype('float32')),
        pl.Series('f_dec1', decs[:, 1].astype('float32'))
    )
    return add_windows(st, cnt)


def item_users(st, i2r, T):
    us = user_counts(
        csr_ptr(i2r['ii'].to_numpy(), st.height),
        i2r['ts'].to_numpy(),
        i2r['et'].to_numpy(),
        T,
        st.height
    )
    names = ['u_6h', 'u_1d', 'u_3d', 'u_7d', 'u_21d', 'uc_21d']
    for j in range(6):
        st = st.with_columns(pl.Series(names[j], us[:, j]))
    return st


def item_first(st, ev_z, cat_z):
    first = ev_z.group_by('item').agg(
        pl.col('ts').min().alias('i_first'),
        pl.len().cast(pl.Int32).alias('i_n')
    )
    ids = first['item'].to_numpy()
    i_first = np.zeros(cat_z.height, 'int32')
    i_first[ids] = first['i_first'].to_numpy()
    i_n = np.zeros(cat_z.height, 'int32')
    i_n[ids] = first['i_n'].to_numpy()
    items_loc = st['item'].to_numpy()
    return st.with_columns(
        pl.Series('i_first', i_first[items_loc]),
        pl.Series('i_n', i_n[items_loc])
    )


def item_stats(idx, ev21, ev_z, cat_z, i2r, T):
    st = window_stats(idx, ev21, cat_z, T)
    st = item_users(st, i2r, T)
    return item_first(st, ev_z, cat_z)


def index_weights(st, i2r):
    n_streams = np.diff(csr_ptr(i2r['ii'].to_numpy(), st.height))
    n_streams = n_streams.astype('float32')
    users_7d = np.where(st['ok'].to_numpy(), st['u_7d'].to_numpy(), 0)
    users_7d = users_7d.astype('float32')
    idx = st.select('item', 'gid', 'loc', 'ok')
    return idx.with_columns(
        pl.Series('tb', (1e-6 * np.log1p(users_7d)).astype('float32')),
        pl.Series('dn35', ((n_streams + 5) ** -0.35).astype('float32')),
        pl.Series('dn50', ((n_streams + 5) ** -0.5).astype('float32')),
        pl.Series('dn25', ((n_streams + 5) ** -0.25).astype('float32')),
        pl.Series('ones', np.ones(st.height, 'float32'))
    )


def active_table(st, T):
    itm = st.filter(pl.col('ok'))
    age = (T - pl.col('i_first')).cast(pl.Float32)
    p_score = 4 * pl.col('c_dec1') + pl.col('f_dec1') + 0.2 * pl.col('v_dec1')
    hot = (pl.col('v_3d') + 1) / (age / H + 2)
    hot = pl.when(age < 3 * DAY).then(hot).otherwise(0.0)
    return itm.with_columns(
        p_score.alias('p_score'),
        (-age).alias('fresh'),
        hot.alias('fresh_hot')
    )


def pop_rank(itm, score, by, name):
    s = pl.col(score).cast(pl.Float64).alias('s')
    t = itm.select(['item'] + by + [s, pl.col('u_21d').alias('t')])
    desc = [False] * len(by) + [True, True, False]
    t = t.sort(by + ['s', 't', 'item'], descending=desc)
    rank = pl.int_range(1, pl.len() + 1).over(by).cast(pl.Int32)
    t = t.with_columns(rank.alias(name)).filter(pl.col(name) <= 700)
    return itm.join(t.select('item', name), on='item', how='left')


def pop_ranks(itm):
    itm = pop_rank(itm, 'v_1d', ['gid', 'loc'], 'pop_loc_v1d')
    itm = pop_rank(itm, 'p_score', ['gid', 'loc'], 'pop_loc_ps')
    itm = pop_rank(itm, 'p_score', ['gid'], 'pop_grp_ps')
    itm = pop_rank(itm, 'fresh', ['gid', 'loc'], 'pop_loc_fresh')
    itm = pop_rank(itm, 'fresh', ['gid'], 'pop_grp_fresh')
    return pop_rank(itm, 'fresh_hot', ['gid', 'loc'], 'pop_loc_fhot')


def item_features(itm, T):
    feat_cols = []
    for name in stat_names:
        feat_cols.append(pl.col(name).alias('z_' + name))
    conv = (pl.col('c_21d') + 0.1) / (pl.col('u_21d') + 1)
    feat_cols.append((T - pl.col('i_first')).alias('z_age'))
    feat_cols.append((T - pl.col('i_last')).alias('z_last'))
    feat_cols.append(conv.cast(pl.Float32).alias('z_conv'))
    n_gl = pl.len().over('gid', 'loc').cast(pl.Int32)
    feat_cols.append(n_gl.alias('z_n_gl'))
    feat_cols.append(pl.len().over('gid').cast(pl.Int32).alias('z_n_grp'))
    return itm.with_columns(feat_cols)


def chunk_requests(rq):
    cols = ['rid', 'user', 'anchor', 'ats', 'mc', 'rg', 'aloc']
    rq = rq.select(pl.col(cols).cast(pl.Int32)).sort('rid')
    gid = pl.col('mc') * 100 + pl.col('rg')
    rq = rq.with_columns(gid.alias('gid')).with_row_index('q')
    return rq.with_columns(pl.col('q').cast(pl.Int32))


def user_events(rq, ue):
    users = rq['user'].unique().to_numpy()
    users = np.sort(users.astype('int32'))
    user = ue['user'].to_numpy()
    u_ptr = csr_ptr(user, int(user[-1]) + 1)
    u, i, t, e = gather_events(
        users,
        u_ptr,
        ue['item'].to_numpy(),
        ue['ts'].to_numpy(),
        ue['et'].to_numpy()
    )
    return pl.DataFrame({'user': u, 'item': i, 'ts': t, 'et': e})


def seen_items(rq, ue, cat_z):
    s = user_events(rq, ue)
    s = s.group_by('user', 'item').agg(
        pl.len().cast(pl.Int32).alias('ui_n'),
        pl.col('ts').max().alias('ui_last'),
        pl.col('ts').min().alias('ui_first'),
        (pl.col('et') == 0).sum().cast(pl.Int32).alias('ui_nv'),
        (pl.col('et') == 1).sum().cast(pl.Int32).alias('ui_nf'),
        (pl.col('et') == 2).sum().cast(pl.Int32).alias('ui_nc'),
        pl.col('ts').filter(pl.col('et') == 1).max().alias('ui_last_f')
    )
    s = s.sort('user', 'item')
    ids = s['item'].to_numpy()
    return s.with_columns(
        pl.Series('gid', cat_z['gid'].to_numpy()[ids]),
        pl.Series('loc', cat_z['loc'].to_numpy()[ids]),
        pl.Series('active', cat_z['active'].to_numpy()[ids])
    )


def excluded(rq, seen, cat_z):
    touched = rq.select('q', 'user')
    touched = touched.join(seen.select('user', 'item'), on='user')
    anchors = rq.select('q', pl.col('anchor').alias('item'))
    ex = pl.concat([touched.select('q', 'item'), anchors]).unique()
    ii = cat_z['ii'].to_numpy()[ex['item'].to_numpy()]
    ex = ex.with_columns(pl.Series('ii', ii))
    return ex.filter(pl.col('ii') >= 0).sort('q', 'ii')


def anchor_sources(rq):
    return rq.select(
        'q',
        pl.col('anchor').alias('item'),
        pl.lit(1.0, dtype=pl.Float32).alias('w'),
        pl.lit(2 ** 62, dtype=pl.Int64).alias('o')
    )


def index_sources(s, cat_z):
    ii = cat_z['ii'].to_numpy()[s['item'].to_numpy()]
    s = s.with_columns(pl.Series('ii', ii))
    s = s.filter(pl.col('ii') >= 0).sort(['q', 'o'])
    return s.select('q', 'ii', 'w')


def user_sources(rq, seen, window, scope, cat_z, T):
    s = seen.filter(pl.col('ui_last') >= T - window)
    s = s.select('user', pl.col('gid').alias('g2'), 'item', 'ui_last')
    s = rq.select('q', 'user', 'gid', 'anchor').join(s, on='user')
    same_mc = pl.col('g2') // 100 == pl.col('gid') // 100
    if scope == 'grp':
        s = s.filter(pl.col('g2') == pl.col('gid'))
    if scope == 'mc':
        s = s.filter(same_mc)
    if scope == 'other':
        s = s.filter(same_mc & (pl.col('g2') != pl.col('gid')))
    s = s.filter(pl.col('item') != pl.col('anchor'))
    s = s.sort(['q', 'ui_last', 'item'], descending=[False, True, False])
    r = pl.int_range(1, pl.len() + 1).over('q').cast(pl.UInt32)
    s = s.with_columns(r.alias('r')).filter(pl.col('r') <= 200)
    w = (0.7 / pl.col('r').cast(pl.Float32).sqrt()).cast(pl.Float32)
    o = pl.col('r').cast(pl.Int64)
    s = s.select('q', 'item', w.alias('w'), o.alias('o'))
    if scope != 'other':
        s = pl.concat([s, anchor_sources(rq)])
    return index_sources(s, cat_z)


def group_sources(rq, seen, cat_z, T):
    s = seen.filter(pl.col('ui_last') >= T - 21 * DAY)
    s = s.select('user', 'gid', 'item', 'ui_last')
    s = rq.select('q', 'user', 'gid', 'anchor').join(s, on=['user', 'gid'])
    s = s.filter(pl.col('item') != pl.col('anchor'))
    s = s.sort(['q', 'ui_last', 'item'], descending=[False, True, False])
    r = pl.int_range(1, pl.len() + 1).over('q').cast(pl.UInt32)
    s = s.with_columns(r.alias('r')).filter(pl.col('r') <= 200)
    w = (0.5 / pl.col('r').cast(pl.Float32)).cast(pl.Float32)
    o = pl.col('r').cast(pl.Int64)
    s = s.select('q', 'item', w.alias('w'), o.alias('o'))
    s = pl.concat([s, anchor_sources(rq)])
    return index_sources(s, cat_z)


def xcf(rq, ex, s, idx, rows, r2i, i2r, decay, norm, top_k):
    ufirst = csr_ptr(rows['urow'].to_numpy(), rows['urow'].max() + 1)
    return xcf_kernel(
        rq['user'].to_numpy(),
        rq['gid'].to_numpy(),
        csr_ptr(ex['q'].to_numpy(), rq.height),
        ex['ii'].to_numpy(),
        csr_ptr(s['q'].to_numpy(), rq.height),
        s['ii'].to_numpy(),
        s['w'].to_numpy(),
        csr_ptr(i2r['ii'].to_numpy(), idx.height),
        i2r['row'].to_numpy(),
        csr_ptr(r2i['row'].to_numpy(), rows.height),
        r2i['ii'].to_numpy(),
        rows['user'].to_numpy(),
        rows['gid'].to_numpy(),
        rows['urow'].to_numpy(),
        ufirst,
        rows['uw'].to_numpy()[ufirst[:-1]],
        idx['ok'].to_numpy(),
        idx['tb'].to_numpy(),
        r2i[decay].to_numpy(),
        idx[norm].to_numpy(),
        top_k
    )


def cf(rq, ex, s, idx, rows, r2i, i2r, decay, norm, top_k, max_rows):
    return cf_kernel(
        rq['user'].to_numpy(),
        rq['gid'].to_numpy(),
        csr_ptr(ex['q'].to_numpy(), rq.height),
        ex['ii'].to_numpy(),
        csr_ptr(s['q'].to_numpy(), rq.height),
        s['ii'].to_numpy(),
        s['w'].to_numpy(),
        csr_ptr(i2r['ii'].to_numpy(), idx.height),
        i2r['row'].to_numpy(),
        csr_ptr(r2i['row'].to_numpy(), rows.height),
        r2i['ii'].to_numpy(),
        rows['user'].to_numpy(),
        rows['w'].to_numpy(),
        idx['ok'].to_numpy(),
        idx['gid'].to_numpy(),
        idx['tb'].to_numpy(),
        r2i[decay].to_numpy(),
        idx[norm].to_numpy(),
        top_k,
        max_rows
    )


def ucf(rq, ex, s, idx, rows, r2i, i2r):
    return ucf_kernel(
        rq['user'].to_numpy(),
        rq['gid'].to_numpy(),
        csr_ptr(ex['q'].to_numpy(), rq.height),
        ex['ii'].to_numpy(),
        csr_ptr(s['q'].to_numpy(), rq.height),
        s['ii'].to_numpy(),
        s['w'].to_numpy(),
        csr_ptr(i2r['ii'].to_numpy(), idx.height),
        i2r['row'].to_numpy(),
        csr_ptr(r2i['row'].to_numpy(), rows.height),
        r2i['ii'].to_numpy(),
        rows['user'].to_numpy(),
        rows['len'].to_numpy(),
        idx['ok'].to_numpy(),
        idx['gid'].to_numpy(),
        idx['tb'].to_numpy(),
        r2i['dec3'].to_numpy(),
        idx['ones'].to_numpy(),
        1.0,
        0.5
    )


def list_table(top_i, top_s, name, idx):
    nq, k = top_i.shape
    found = top_i.ravel() >= 0
    q = np.repeat(np.arange(nq, dtype='int32'), k)[found]
    rank = np.tile(np.arange(1, k + 1, dtype='int16'), nq)[found]
    share = (top_s / np.maximum(top_s[:, :1], 1e-12)).ravel()[found]
    item = idx['item'].to_numpy()[top_i.ravel()[found]]
    t = pl.DataFrame({'q': q, 'item': item})
    t = t.with_columns(
        pl.Series('z_r_' + name, rank),
        pl.Series('z_s_' + name, share.astype('float32'))
    )
    if name == 'xmc' or name == 'xgrp':
        raw = np.log1p(top_s.ravel()[found] * 1e3).astype('float32')
        t = t.with_columns(pl.Series('z_raw_' + name, raw))
    return t


def add_list(f, top_i, top_s, name, idx):
    t = list_table(top_i, top_s, name, idx)
    return f.join(t, on=['q', 'item'], how='left')


def two_hop(l_xmc, cat_z):
    top = l_xmc.filter(pl.col('z_r_xmc') <= 100)
    ii = cat_z['ii'].to_numpy()[top['item'].to_numpy()]
    return top.select('q', pl.Series('ii', ii), pl.col('z_s_xmc').alias('w'))


def xmc_list(rq, seen, ex, T, cat_z, idx, rows, r2i, i2r):
    s = user_sources(rq, seen, 21 * DAY, 'mc', cat_z, T)
    top_i, top_s = xcf(rq, ex, s, idx, rows, r2i, i2r, 'dec7', 'dn35', 3000)
    return list_table(top_i, top_s, 'xmc', idx)


def x2hop_list(rq, ex, l_xmc, cat_z, idx, rows, r2i, i2r):
    s = two_hop(l_xmc, cat_z)
    top_i, top_s = cf(
        rq,
        ex,
        s,
        idx,
        rows,
        r2i,
        i2r,
        'dec3',
        'dn50',
        1000,
        300
    )
    return list_table(top_i, top_s, 'x2hop', idx)


def pop_list(rq, ex, itm, by, name):
    table = itm.filter(pl.col(name).is_not_null())
    table = table.select(by + ['item', pl.col(name).alias('r')])
    c = rq.select('q', 'gid', pl.col('aloc').alias('loc'))
    c = c.join(table, on=by).select('q', 'item', 'r')
    c = c.join(ex, on=['q', 'item'], how='anti').sort(['q', 'r'])
    rank = pl.int_range(1, pl.len() + 1).over('q').cast(pl.Int16)
    c = c.with_columns(rank.alias('z_r_' + name))
    c = c.filter(pl.col('z_r_' + name) <= 300)
    return c.select('q', 'item', 'z_r_' + name)


def user_locations(rq, seen, T):
    week = seen.filter(pl.col('ui_last') >= T - 7 * DAY)
    n = week.group_by('user', 'gid', 'loc').agg(
        pl.len().cast(pl.Float32).alias('n')
    )
    return rq.select('q', 'user', 'gid').join(n, on=['user', 'gid'])


def top_locations(rq, seen, T):
    anchor_loc = rq.select(
        'q',
        'gid',
        pl.col('aloc').alias('loc'),
        pl.lit(1.0, dtype=pl.Float32).alias('n')
    )
    ul_q = user_locations(rq, seen, T).select('q', 'gid', 'loc', 'n')
    rl = pl.concat([ul_q, anchor_loc])
    rl = rl.group_by('q', 'gid', 'loc').agg(pl.col('n').sum())
    rl = rl.sort(['q', 'n', 'loc'], descending=[False, True, False])
    share = pl.col('n') / pl.col('n').sum().over('q')
    lr = pl.int_range(1, pl.len() + 1).over('q')
    rl = rl.with_columns(share.alias('share'), lr.alias('lr'))
    return rl.filter(pl.col('lr') <= 5)


def user_loc_list(rl, ex, itm, base, name):
    table = itm.filter(pl.col(base).is_not_null())
    table = table.select('gid', 'loc', 'item', pl.col(base).alias('r'))
    c = rl.join(table, on=['gid', 'loc'])
    score = -(pl.col('r').cast(pl.Float32) - 0.5) / pl.col('share')
    c = c.with_columns(score.alias('score'))
    c = c.join(ex, on=['q', 'item'], how='anti')
    order = ['q', 'score', 'lr', 'r']
    c = c.sort(order, descending=[False, True, False, False])
    rank = pl.int_range(1, pl.len() + 1).over('q').cast(pl.Int16)
    c = c.with_columns(rank.alias('z_r_' + name))
    c = c.filter(pl.col('z_r_' + name) <= 300)
    return c.select('q', 'item', 'z_r_' + name)


def z_user_history(rq, seen, T):
    s = seen.filter(pl.col('active') & (pl.col('ui_nc') == 0))
    s = s.select(
        'user', 'gid', 'item', 'ui_last', 'ui_first', 'ui_n', 'ui_nv',
        'ui_nf', 'ui_last_f'
    )
    uh = rq.select('q', 'user', 'gid', 'anchor').join(s, on=['user', 'gid'])
    uh = uh.filter(pl.col('item') != pl.col('anchor'))
    uh = uh.sort(['q', 'ui_last', 'item'], descending=[False, True, False])
    rank = pl.int_range(1, pl.len() + 1).over('q').cast(pl.Int32)
    uh = uh.with_columns(rank.alias('z_uh_rk'))
    uh = uh.filter(pl.col('z_uh_rk') <= 300)
    return uh.select(
        'q',
        'item',
        'z_uh_rk',
        pl.col('ui_n').alias('z_ui_n'),
        pl.col('ui_nv').alias('z_ui_nv'),
        pl.col('ui_nf').alias('z_ui_nf'),
        (T - pl.col('ui_last')).alias('z_ui_dt_last'),
        (T - pl.col('ui_first')).alias('z_ui_dt_first'),
        (T - pl.col('ui_last_f')).alias('z_ui_dt_fav')
    )


def old_pool(rq, old):
    old = old.select(pl.col('rid', 'item').cast(pl.Int32))
    old = old.join(rq.select('rid', 'q'), on='rid').select('q', 'item')
    return old.unique().with_columns(pl.lit(True).alias('in_old'))


def first_places(t, name, n):
    return t.filter(pl.col('z_r_' + name) <= n).select('q', 'item')


def mark_pools(new, old):
    f = pl.concat([new, old.select('q', 'item')]).unique()
    new = new.with_columns(pl.lit(True).alias('in_new'))
    f = f.join(new, on=['q', 'item'], how='left')
    f = f.join(old, on=['q', 'item'], how='left')
    return f.with_columns(
        pl.col('in_new').fill_null(False),
        pl.col('in_old').fill_null(False)
    )


def new_pool(rq, seen, ex, old, uh, l_xmc, l_x2hop, T, itm):
    rl = top_locations(rq, seen, T)
    l_fresh = user_loc_list(rl, ex, itm, 'pop_loc_fresh', 'pop_uloc_fresh')
    l_v1d = pop_list(rq, ex, itm, ['gid', 'loc'], 'pop_loc_v1d')
    new = pl.concat([
        uh.select('q', 'item'),
        first_places(l_xmc, 'xmc', 1000),
        first_places(l_x2hop, 'x2hop', 300),
        first_places(l_fresh, 'pop_uloc_fresh', 100),
        first_places(l_v1d, 'pop_loc_v1d', 100)
    ]).unique()
    f = mark_pools(new, old_pool(rq, old))
    for t in [l_xmc, l_x2hop, l_fresh, l_v1d]:
        f = f.join(t, on=['q', 'item'], how='left')
    return f


def add_cross(f, rq, seen, ex, T, cat_z, idx, rows, r2i, i2r):
    s = user_sources(rq, seen, 21 * DAY, 'mc', cat_z, T)
    ex0 = ex.head(0)
    top_i, top_s = xcf(rq, ex0, s, idx, rows, r2i, i2r, 'dec7', 'dn35', 1000)
    f = add_list(f, top_i, top_s, 'xmcall', idx)
    top_i, top_s = xcf(rq, ex, s, idx, rows, r2i, i2r, 'dec7c', 'ones', 300)
    f = add_list(f, top_i, top_s, 'xmcc', idx)
    s = user_sources(rq, seen, 21 * DAY, 'grp', cat_z, T)
    top_i, top_s = xcf(rq, ex, s, idx, rows, r2i, i2r, 'dec7', 'dn35', 1000)
    f = add_list(f, top_i, top_s, 'xgrp', idx)
    s = user_sources(rq, seen, 21 * DAY, 'other', cat_z, T)
    top_i, top_s = xcf(rq, ex, s, idx, rows, r2i, i2r, 'dec7', 'dn35', 1000)
    f = add_list(f, top_i, top_s, 'xoth', idx)
    s = user_sources(rq, seen, DAY, 'mc', cat_z, T)
    top_i, top_s = xcf(rq, ex, s, idx, rows, r2i, i2r, 'dec7', 'dn35', 300)
    return add_list(f, top_i, top_s, 'xmc24h', idx)


def add_other(f, rq, seen, ex, T, cat_z, idx, rows, r2i, i2r):
    s = index_sources(anchor_sources(rq), cat_z)
    top_i, top_s = cf(rq, ex, s, idx, rows, r2i, i2r, 'dec3',
        'dn25', 300, 1000)
    f = add_list(f, top_i, top_s, 'cva', idx)
    s = group_sources(rq, seen, cat_z, T)
    top_i, top_s = ucf(rq, ex, s, idx, rows, r2i, i2r)
    return add_list(f, top_i, top_s, 'ucf', idx)


def add_pop(f, rq, seen, ex, T, itm):
    pair = ['q', 'item']
    t = pop_list(rq, ex, itm, ['gid', 'loc'], 'pop_loc_ps')
    f = f.join(t, on=pair, how='left')
    t = pop_list(rq, ex, itm, ['gid'], 'pop_grp_ps')
    f = f.join(t, on=pair, how='left')
    t = pop_list(rq, ex, itm, ['gid', 'loc'], 'pop_loc_fresh')
    f = f.join(t, on=pair, how='left')
    t = pop_list(rq, ex, itm, ['gid'], 'pop_grp_fresh')
    f = f.join(t, on=pair, how='left')
    t = pop_list(rq, ex, itm, ['gid', 'loc'], 'pop_loc_fhot')
    f = f.join(t, on=pair, how='left')
    rl = top_locations(rq, seen, T)
    t = user_loc_list(rl, ex, itm, 'pop_loc_ps', 'pop_uloc_ps')
    return f.join(t, on=pair, how='left')


def listed(names):
    out = []
    for name in names:
        out.append(pl.col('z_r_' + name).is_not_null().cast(pl.Int8))
    return out


def source_count(s, nq):
    ptr = csr_ptr(s['q'].to_numpy(), nq)
    return np.diff(ptr).astype('int32')


def request_info(rq, seen, cat_z, T):
    s_mc = user_sources(rq, seen, 21 * DAY, 'mc', cat_z, T)
    s_grp = user_sources(rq, seen, 21 * DAY, 'grp', cat_z, T)
    s_oth = user_sources(rq, seen, 21 * DAY, 'other', cat_z, T)
    dt_anchor = (T - pl.col('ats')).alias('z_dt_anchor')
    info = rq.select('q', 'rid', 'aloc', dt_anchor)
    return info.with_columns(
        pl.Series('z_nsrc_mc', source_count(s_mc, rq.height)),
        pl.Series('z_nsrc_grp', source_count(s_grp, rq.height)),
        pl.Series('z_nsrc_oth', source_count(s_oth, rq.height))
    )


def loc_share_z(rq, seen, T):
    ul_q = user_locations(rq, seen, T)
    share = pl.col('n') / pl.col('n').sum().over('q')
    ul_q = ul_q.with_columns(share.cast(pl.Float32).alias('z_ul_share'))
    return ul_q.select('q', 'loc', 'z_ul_share')


def z_finish(f, rq, seen, uh, T, cat_z, idx, itm):
    f = f.with_columns(
        pl.sum_horizontal(listed(sc_names)).alias('z_nsrc'),
        pl.sum_horizontal(listed(pop_names)).alias('z_npop')
    )
    f = f.join(uh, on=['q', 'item'], how='left')
    f = f.join(itm.select(['item'] + item_cols), on='item', how='left')
    f = f.join(request_info(rq, seen, cat_z, T), on='q', how='left')
    ii = cat_z['ii'].to_numpy()[f['item'].to_numpy()]
    it_loc = idx['loc'].to_numpy()
    loc = np.where(ii >= 0, it_loc[np.maximum(ii, 0)], -1)
    f = f.with_columns(pl.Series('loc', loc.astype('int32')))
    f = f.join(loc_share_z(rq, seen, T), on=['q', 'loc'], how='left')
    n_uh = pl.col('z_uh_rk').is_not_null().sum().over('q')
    f = f.with_columns(
        (pl.col('loc') == pl.col('aloc')).cast(pl.Int8).alias('z_same_loc'),
        pl.col('z_ul_share').fill_null(0.0),
        n_uh.cast(pl.Int32).alias('z_n_uh'),
        pl.len().over('q').cast(pl.Int32).alias('z_n_rows')
    )
    keys = pl.col('rid', 'item', 'in_old', 'in_new')
    f = f.select(keys, pl.col(z_cols).cast(pl.Float32))
    return f.sort('rid', 'item')


def z_chunk(rq, old, T, ue, cat_z, idx, rows, r2i, i2r, itm):
    rq = chunk_requests(rq)
    seen = seen_items(rq, ue, cat_z)
    ex = excluded(rq, seen, cat_z)
    uh = z_user_history(rq, seen, T)
    l_xmc = xmc_list(rq, seen, ex, T, cat_z, idx, rows, r2i, i2r)
    l_x2hop = x2hop_list(rq, ex, l_xmc, cat_z, idx, rows, r2i, i2r)
    f = new_pool(rq, seen, ex, old, uh, l_xmc, l_x2hop, T, itm)
    f = add_cross(f, rq, seen, ex, T, cat_z, idx, rows, r2i, i2r)
    f = add_other(f, rq, seen, ex, T, cat_z, idx, rows, r2i, i2r)
    f = add_pop(f, rq, seen, ex, T, itm)
    return z_finish(f, rq, seen, uh, T, cat_z, idx, itm)


def z_table(ev, items, req, old, T):
    ev_z = ev.filter(pl.col('ts') < T).select('user', 'item', 'et', 'ts')
    cat_z = catalog_z(items, ev_z, T)
    ev21 = window_z(ev_z, cat_z, T)
    idx = item_index(ev21, cat_z)
    cat_z = add_ii(cat_z, idx)
    en = stream_entries(ev21, cat_z)
    rows = stream_rows(en)
    r2i = row_items(en, rows, T)
    i2r = item_rows(en)
    st = item_stats(idx, ev21, ev_z, cat_z, i2r, T)
    idx = index_weights(st, i2r)
    itm = item_features(pop_ranks(active_table(st, T)), T)
    ue = ev_z.sort('user')
    del ev_z, ev21, en, st
    parts = []
    for start in range(0, req.height, CHUNK):
        rq = req.slice(start, CHUNK)
        rq_old = old.join(rq.select('rid'), on='rid', how='semi')
        z = z_chunk(rq, rq_old, T, ue, cat_z, idx, rows, r2i, i2r, itm)
        parts.append(z)
    return pl.concat(parts)


def z_fold(ev, items, k):
    req = pl.read_parquet(f'{FOLDS}/req_{k}.parquet').sort('rid')
    old = pl.read_parquet(f'{FOLDS}/fold_{k}.parquet', columns=['rid', 'item'])
    z = z_table(ev, items, req, old, -k * DAY)
    return z.filter(pl.col('in_old')).drop('in_old', 'in_new')


def test_requests(items):
    rq = pl.read_parquet(f'{PREP}/req_test.parquet')
    rq = rq.filter(pl.col('in_stepik')).with_row_index('rid')
    rq = rq.with_columns(pl.col('rid').cast(pl.Int32))
    anchors = items.select(
        pl.col('item').alias('anchor'),
        'mc',
        'rg',
        pl.col('loc').alias('aloc')
    )
    return rq.join(anchors, on='anchor', how='left').sort('rid')


def fallback_table(items, ev):
    good = pl.col('active') & (pl.col('mc') >= 0) & (pl.col('rg') >= 0)
    fb = items.filter(good).select('item', 'mc', 'rg')
    last = item_times(recent_events(ev, 0)).select('item', 'it_last_ts')
    fb = fb.join(last, on='item', how='left')
    fb = fb.sort('it_last_ts', descending=True, nulls_last=True)
    return fb.group_by('mc', 'rg', maintain_order=True).head(200)


def test_pool(ev, items, rq_t):
    first = rq_t.filter(pl.col('rid') < TEST_CHUNK)
    pool = pool_table(ev, items, first, 0)
    pool.write_parquet(f'{TEST}/chunk_000.parquet')
    second = rq_t.filter(pl.col('rid') >= TEST_CHUNK)
    pool = pool_table(ev, items, second, 0)
    pool.write_parquet(f'{TEST}/chunk_001.parquet')


@dag(
    schedule=None,
    dag_id='etl',
    start_date=pendulum.datetime(2026, 12, 1, tz='UTC'),
    catchup=False,
    tags=['i2i']
)
def etl():

    @task()
    def extract():

        if not os.path.exists(f'{PREP}/req_test.parquet'):
            prepare()
            print('Подготовленные таблицы собраны')

    @task()
    def transform():
        ev = pl.read_parquet(f'{PREP}/events.parquet')
        items = pl.read_parquet(f'{PREP}/items.parquet')

        os.makedirs(FOLDS, exist_ok=True)
        for k in CUTOFFS:
            if not os.path.exists(f'{FOLDS}/fold_{k}.parquet'):
                build_fold(ev, items, k)
                print('Собран срез', k)
        for k in CUTOFFS:
            path = f'{FOLDS}/fold_{k}_z.parquet'
            if not os.path.exists(path):
                z_fold(ev, items, k).write_parquet(path)
                print('Собраны z-признаки среза', k)

        os.makedirs(TEST, exist_ok=True)
        if not os.path.exists(f'{TEST}/req.parquet'):
            test_requests(items).write_parquet(f'{TEST}/req.parquet')
        rq_t = pl.read_parquet(f'{TEST}/req.parquet')
        if not os.path.exists(f'{TEST}/cb.parquet'):
            users_t = rq_t.select('user').unique()
            cb = contacted_before(ev, users_t, 0)
            cb.write_parquet(f'{TEST}/cb.parquet')
        if not os.path.exists(f'{TEST}/fallback.parquet'):
            fallback_table(items, ev).write_parquet(f'{TEST}/fallback.parquet')
        done = os.path.exists(f'{TEST}/chunk_000.parquet')
        done = done and os.path.exists(f'{TEST}/chunk_001.parquet')
        if not done:
            test_pool(ev, items, rq_t)
            print('Собраны кандидаты запросов stepik')
        if not os.path.exists(f'{TEST}/z_test_stepik.parquet'):
            cols = ['rid', 'item']
            old_t = pl.concat([
                pl.read_parquet(f'{TEST}/chunk_000.parquet', columns=cols),
                pl.read_parquet(f'{TEST}/chunk_001.parquet', columns=cols)
            ])
            z_t = z_table(ev, items, rq_t, old_t, 0)
            z_t.write_parquet(f'{TEST}/z_test_stepik.parquet')
            print('Собраны z-признаки запросов stepik')

    @task()
    def score():
        import lightgbm as lgb
        import mlflow
        import torch

        mlflow.set_tracking_uri(TRACKING_URI)
        client = mlflow.MlflowClient()
        mv = client.get_model_version_by_alias(MODEL_NAME, 'production')
        version = mv.version

        model_dir = f'{WORK_DIR}/models_v{version}'
        os.makedirs(model_dir, exist_ok=True)
        mlflow.artifacts.download_artifacts(
            artifact_uri=f'models:/{MODEL_NAME}@production',
            dst_path=model_dir
        )

        device = 'cuda' if torch.cuda.is_available() else 'cpu'

        boosters = []
        for seed in [7, 11, 23]:
            path = f'{model_dir}/zf_s{seed}.txt'
            boosters.append(lgb.Booster(model_file=path))
        feats = boosters[0].feature_name()

        nets = []
        for seed in [0, 1, 2]:
            path = f'{model_dir}/nnzf_s{seed}.pt'
            ck = torch.load(path, map_location=device, weights_only=False)
            net = torch.nn.Sequential(
                torch.nn.Linear(ck['dim'], 512),
                torch.nn.GELU(),
                torch.nn.Dropout(0.1),
                torch.nn.Linear(512, 256),
                torch.nn.GELU(),
                torch.nn.Dropout(0.1),
                torch.nn.Linear(256, 64),
                torch.nn.GELU(),
                torch.nn.Linear(64, 1)
            ).to(device)
            net.load_state_dict(ck['state'])
            net.eval()
            nets.append(net)

        mu = ck['mu'].astype(np.float32)
        sd = ck['sd'].astype(np.float32)

        req = pd.read_parquet(f'{TEST}/req.parquet')

        tops = []
        for lo in range(0, len(req), BATCH):
            flt = [('rid', '>=', lo), ('rid', '<', lo + BATCH)]
            part = pd.concat([
                pd.read_parquet(f'{TEST}/chunk_000.parquet', filters=flt),
                pd.read_parquet(f'{TEST}/chunk_001.parquet', filters=flt)
            ])
            z = pd.read_parquet(
                f'{TEST}/z_test_stepik.parquet',
                filters=flt + [('in_old', '==', True)]
            )
            part = part.merge(z, on=['rid', 'item'], how='left')

            X = part[feats].to_numpy(np.float32)
            preds = []
            for booster in boosters:
                preds.append(booster.predict(X, num_threads=16))
            p_lgb = np.mean(preds, axis=0)

            X = np.sign(X) * np.log1p(np.abs(X))
            nul = np.isnan(X[:, ck['null_cols']]).astype(np.float32)
            X = (X - mu) / sd
            X = np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)
            X = np.clip(X, -8, 8)
            Z = torch.from_numpy(np.concatenate([X, nul], axis=1))

            preds = []
            with torch.no_grad():
                for net in nets:
                    out = []
                    for s in range(0, len(Z), 131072):
                        p = net(Z[s:s + 131072].to(device)).squeeze(1)
                        out.append(p.cpu().numpy())
                    preds.append(np.concatenate(out))
            p_mlp = np.mean(preds, axis=0)

            sc = part[['rid', 'item']].copy()
            sc['lgb'] = p_lgb
            sc['mlp'] = p_mlp
            for col in ['lgb', 'mlp']:
                mean = sc.groupby('rid')[col].transform('mean')
                std = sc.groupby('rid')[col].transform('std', ddof=0)
                sc[col] = (sc[col] - mean) / (std.fillna(0) + 1e-9)
            sc['score'] = 0.5 * sc['lgb'] + 0.5 * sc['mlp']

            sc = sc.sort_values(['rid', 'score'], ascending=[True, False])
            tops.append(sc.groupby('rid').head(10))
            print('Запросы с', lo, 'строк:', len(part))

        top = pd.concat(tops)[['rid', 'item', 'score']]

        fallback = pd.read_parquet(f'{TEST}/fallback.parquet')
        written = pd.read_parquet(f'{TEST}/cb.parquet')

        counts = req['rid'].map(top.groupby('rid').size()).fillna(0)
        fill = req[counts < 10][['rid', 'user', 'anchor', 'mc', 'rg']]
        fill = fill.merge(fallback[['item', 'mc', 'rg']], on=['mc', 'rg'])
        fill = fill[fill['item'] != fill['anchor']]

        fill = fill.merge(written, on=['user', 'item'], how='left',
                          indicator=True)
        fill = fill[fill['_merge'] == 'left_only'].drop(columns='_merge')
        fill = fill.merge(top[['rid', 'item']], on=['rid', 'item'],
                          how='left', indicator=True)
        fill = fill[fill['_merge'] == 'left_only']

        fill['score'] = -1e6 - fill.groupby('rid').cumcount()
        top = pd.concat([top, fill[['rid', 'item', 'score']]])
        top = top.sort_values(['rid', 'score'], ascending=[True, False])
        top = top.groupby('rid').head(10)

        items = pd.read_parquet(
            f'{PREP}/items.parquet',
            columns=['item', 'item_id']
        )
        top = top.merge(items, on='item')
        top = top.sort_values(['rid', 'score'], ascending=[True, False])
        lists = top.groupby('rid')['item_id'].agg(list)

        raw = pd.read_parquet(f'{RAW}/requests.parquet')
        res = req[['rid', 'request_id']].merge(raw, on='request_id')
        res = res[res['rid'].isin(lists.index)]
        res['items'] = res['rid'].map(lists)
        res['model_version'] = str(version)
        res = res.rename(columns={'anchor_item_id': 'item_id'})
        res = res[['user_id', 'item_id', 'items', 'model_version']]

        path = f'{WORK_DIR}/recommendations_v{version}.parquet'
        res.to_parquet(path, index=False)
        print('Списков:', len(res))

        return path

    @task()
    def load(path):
        import psycopg

        recs = pd.read_parquet(path)

        groups = pd.read_parquet(
            f'{RAW}/catalog.parquet',
            columns=['item_id', 'microcat_id', 'region_id']
        )
        groups = groups.dropna().astype('int64')


        hist = f'{RAW}/history.parquet'
        contacts = pd.read_parquet(
            hist,
            columns=['item_id'],
            filters=[('event_type', '==', 'first_text_message')]
        )
        views = pd.read_parquet(
            hist,
            columns=['item_id'],
            filters=[('event_type', '==', 'view')]
        )
        pop = groups.copy()
        pop['contacts'] = pop['item_id'].map(
            contacts['item_id'].value_counts()).fillna(0)
        pop['views'] = pop['item_id'].map(
            views['item_id'].value_counts()).fillna(0)
        pop = pop.sort_values(
            ['contacts', 'views', 'item_id'],
            ascending=[False, False, True]
        )

        keys = ['microcat_id', 'region_id']
        fallback = pop.groupby(keys).head(11)
        fallback = fallback.groupby(keys)['item_id'].agg(list)
        fallback = fallback.reset_index(name='items')

        recs['items'] = ['{' + ','.join(map(str, x)) + '}'
                         for x in recs['items']]
        fallback['items'] = ['{' + ','.join(map(str, x)) + '}'
                             for x in fallback['items']]

        tables = [
            ('recommendations', recs),
            ('fallback', fallback),
            ('item_group', groups)
        ]
        for name, df in tables:
            cols = ', '.join(df.columns)
            sql = f'COPY {name} ({cols}) FROM STDIN (FORMAT csv)'
            with psycopg.connect(DB_URL) as conn:
                conn.execute(f'TRUNCATE {name}')
                with conn.cursor().copy(sql) as copy:
                    copy.write(df.to_csv(index=False, header=False))
            print(name, len(df))

    path = score()
    extract() >> transform() >> path
    load(path)


etl()
