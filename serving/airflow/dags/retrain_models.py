import pendulum

from airflow.sdk import dag, task


ROOT = '/opt/i2i'
FOLDS_DIR = f'{ROOT}/artifacts/folds'
WORK_DIR = f'{ROOT}/artifacts/runs/retrain'

TRACKING_URI = 'http://host.docker.internal:5000'
MODEL_NAME = 'reco-ranker'
RUN_NAME = 'retrain'

SERVICE_COLS = [
    'rid', 'item', 'user', 'anchor', 'mc', 'rg', 'aloc', 'loc', 'y'
]

LGB_PARAMS = {
    'objective': 'lambdarank',
    'learning_rate': 0.05,
    'num_leaves': 63,
    'min_data_in_leaf': 200,
    'feature_fraction': 0.7,
    'bagging_fraction': 0.8,
    'bagging_freq': 1,
    'lambda_l2': 10.0,
    'lambdarank_truncation_level': 30,
    'verbose': -1,
    'max_bin': 255,
    'min_data_in_bin': 3
}


@dag(
    schedule=None,
    dag_id='retrain_models',
    start_date=pendulum.datetime(2026, 12, 1, tz='UTC'),
    catchup=False,
    params={'reduced': True},
    tags=['i2i']
)
def retrain_models():

    @task()
    def train(stage, params=None):
        import os
        import lightgbm as lgb
        import numpy as np
        import pandas as pd
        import torch

        folds = list(range(2, 11))
        if stage == 'final':
            folds = list(range(1, 11))
        rounds, epochs, batch, threads = 700, 10, 1024, 8

        reduced = params['reduced']
        if reduced:
            folds = folds[:2]
            rounds, epochs, batch, threads = 80, 2, 256, 6

        out = f'{WORK_DIR}/{stage}'
        os.makedirs(out, exist_ok=True)
        device = 'cuda' if torch.cuda.is_available() else 'cpu'
        torch.set_num_threads(6)

        parts = []
        labels = []
        groups = []
        for k in folds:
            path = f'{FOLDS_DIR}/fold_{k}.parquet'
            flt = None
            if reduced:
                ry = pd.read_parquet(path, columns=['rid', 'y'])
                rids = np.sort(ry.loc[ry['y'] > 0, 'rid'].unique())
                rng = np.random.default_rng(42 + k)
                keep = np.sort(rng.choice(rids, 3000, replace=False))
                flt = [('rid', 'in', keep.tolist())]

            fold = pd.read_parquet(path, filters=flt)
            z = pd.read_parquet(f'{FOLDS_DIR}/fold_{k}_z.parquet', filters=flt)
            f = fold.merge(z, on=['rid', 'item'], how='left')
            del fold, z

            r = np.random.default_rng(100 + k).random(len(f))
            r = r.astype(np.float32)
            has_target = f.groupby('rid')['y'].transform('max') > 0
            f = f[has_target & ((f['y'] == 1) | (r < 0.3))]
            f = f.sort_values('rid', kind='stable')

            feats = [c for c in f.columns if c not in SERVICE_COLS]
            groups.append(f.groupby('rid').size().to_numpy())
            labels.append(f['y'].to_numpy())
            parts.append(f[feats].to_numpy(np.float32))
            print(stage, 'срез', k, 'строк:', len(f))
            del f

        X = np.concatenate(parts)
        y = np.concatenate(labels)
        group = np.concatenate(groups)
        del parts


        bin_params = {'max_bin': 255, 'min_data_in_bin': 3,
                       'num_threads': threads, 'verbose': -1}
        data = lgb.Dataset(X, y, group=group, feature_name=feats,
                           params=bin_params)
        data.construct()

        for seed in [7, 11, 23]:
            lgb_params = LGB_PARAMS.copy()
            lgb_params['num_threads'] = threads
            lgb_params['seed'] = seed
            model = lgb.train(lgb_params, data, num_boost_round=rounds)
            model.save_model(f'{out}/zf_s{seed}.txt')
            print(stage, 'LightGBM, зерно', seed)
        del data

        step = 1000000
        for s in range(0, len(X), step):
            b = X[s:s + step]
            b[:] = np.sign(b) * np.log1p(np.abs(b))

        null_cols = []
        mu = []
        sd = []
        for i in range(X.shape[1]):
            if np.isnan(X[:, i]).any():
                null_cols.append(i)
            mu.append(np.nanmean(X[:, i], dtype=np.float64))
            sd.append(np.nanstd(X[:, i], dtype=np.float64))
        mu = np.nan_to_num(np.array(mu))
        sd = np.nan_to_num(np.array(sd)) + 1e-6
        nul = np.isnan(X[:, null_cols]).astype(np.uint8)

        for s in range(0, len(X), step):
            b = X[s:s + step]
            b -= mu.astype(np.float32)
            b /= sd.astype(np.float32)
            np.nan_to_num(b, copy=False, nan=0.0, posinf=0.0, neginf=0.0)
            np.clip(b, -8, 8, out=b)

        y = y.astype(np.float32)
        counts = group.astype(np.int64)
        starts = np.concatenate([[0], np.cumsum(counts)[:-1]])
        steps = (len(counts) + batch - 1) // batch
        dim = X.shape[1] + nul.shape[1]

        for seed in [0, 1, 2]:
            torch.manual_seed(seed)
            rng = np.random.default_rng(seed)
            net = torch.nn.Sequential(
                torch.nn.Linear(dim, 512),
                torch.nn.GELU(),
                torch.nn.Dropout(0.1),
                torch.nn.Linear(512, 256),
                torch.nn.GELU(),
                torch.nn.Dropout(0.1),
                torch.nn.Linear(256, 64),
                torch.nn.GELU(),
                torch.nn.Linear(64, 1)
            ).to(device)
            opt = torch.optim.AdamW(net.parameters(), lr=2e-3,
                                    weight_decay=1e-4)
            sched = torch.optim.lr_scheduler.OneCycleLR(
                opt, max_lr=2e-3, total_steps=epochs * steps)

            for epoch in range(epochs):
                order = rng.permutation(len(counts))
                total = 0.0
                for s in range(0, len(order), batch):
                    gb = np.sort(order[s:s + batch])
                    rows = []
                    for g in gb:
                        rows.append(np.arange(starts[g],
                                              starts[g] + counts[g]))
                    rows = np.concatenate(rows)
                    gid = np.repeat(np.arange(len(gb)), counts[gb])
                    gid = torch.from_numpy(gid).to(device)
                    xb = torch.cat([
                        torch.from_numpy(X[rows]),
                        torch.from_numpy(nul[rows]).float()
                    ], dim=1).to(device)
                    yb = torch.from_numpy(y[rows]).to(device)
                    logit = net(xb).squeeze(1)


                    n = len(gb)
                    mx = torch.full((n,), -1e9, device=device)
                    mx = mx.scatter_reduce(0, gid, logit.detach(),
                                           reduce='amax')
                    lse = torch.zeros(n, device=device).index_add_(
                        0, gid, torch.exp(logit - mx[gid]))
                    lse = torch.log(lse) + mx
                    npos = torch.zeros(n, device=device).index_add_(
                        0, gid, yb)
                    lp = torch.zeros(n, device=device).index_add_(
                        0, gid, yb * (logit - lse[gid]))
                    loss = -(lp / npos.clamp(min=1))[npos > 0].mean()

                    opt.zero_grad()
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(net.parameters(), 5.0)
                    opt.step()
                    sched.step()
                    total += float(loss)
                print(stage, 'MLP, зерно', seed, 'эпоха', epoch + 1,
                      'loss', round(total / steps, 4))

            torch.save({
                'state': net.state_dict(),
                'mu': mu,
                'sd': sd,
                'null_cols': null_cols,
                'feats': feats,
                'hidden': 512,
                'dim': dim
            }, f'{out}/nnzf_s{seed}.pt')

        return {
            'model_dir': out,
            'reduced': reduced,
            'folds': str(folds),
            'rounds': rounds,
            'epochs': epochs,
            'batch': batch
        }

    @task()
    def evaluate(valid):
        import lightgbm as lgb
        import numpy as np
        import pandas as pd
        import torch

        model_dir = valid['model_dir']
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

        path = f'{FOLDS_DIR}/fold_1.parquet'
        rids = pd.read_parquet(path, columns=['rid'])['rid'].unique()
        rids = np.sort(rids)
        scores = []
        for i in range(0, len(rids), 2500):
            last = rids[min(i + 2499, len(rids) - 1)]
            flt = [('rid', '>=', rids[i]), ('rid', '<=', last)]
            f = pd.read_parquet(path, filters=flt)
            z = pd.read_parquet(f'{FOLDS_DIR}/fold_1_z.parquet', filters=flt)
            f = f.merge(z, on=['rid', 'item'], how='left')

            X = f[feats].to_numpy(np.float32)
            preds = []
            for booster in boosters:
                preds.append(booster.predict(X, num_threads=12))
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

            sc = f[['rid', 'item']].copy()
            sc['lgb'] = p_lgb
            sc['mlp'] = p_mlp
            for col in ['lgb', 'mlp']:
                mean = sc.groupby('rid')[col].transform('mean')
                std = sc.groupby('rid')[col].transform('std', ddof=0)
                sc[f'z_{col}'] = (sc[col] - mean) / (std.fillna(0) + 1e-9)
            sc['blend'] = 0.5 * sc['z_lgb'] + 0.5 * sc['z_mlp']
            scores.append(sc)
            print('Оценено запросов:', min(i + 2500, len(rids)))

        scores = pd.concat(scores)

        tg = pd.read_parquet(f'{FOLDS_DIR}/targets_1.parquet')
        tg = tg[['rid', 'item']].drop_duplicates()
        n_rel = tg.groupby('rid').size()
        ideal = np.cumsum(1 / np.log2(np.arange(2, 12)))
        idcg = ideal[np.minimum(n_rel.to_numpy(), 10) - 1]

        metrics = {}
        for name in ['lgb', 'mlp', 'blend']:
            top = scores.sort_values(
                ['rid', name, 'item'],
                ascending=[True, False, True]
            )
            top['rank'] = top.groupby('rid').cumcount() + 1
            top = top[top['rank'] <= 10]
            hits = top.merge(tg, on=['rid', 'item'])
            hits['gain'] = 1 / np.log2(hits['rank'] + 1)
            dcg = hits.groupby('rid')['gain'].sum()
            dcg = dcg.reindex(n_rel.index, fill_value=0).to_numpy()
            metrics[f'{name}_ndcg10'] = float((dcg / idcg).mean())

        print(metrics)
        return metrics

    @task()
    def register(final, metrics):
        import mlflow

        mlflow.set_tracking_uri(TRACKING_URI)
        mlflow.set_experiment(MODEL_NAME)

        with mlflow.start_run(run_name=RUN_NAME) as run:
            mlflow.log_params(final)
            mlflow.log_metrics(metrics)
            mlflow.log_artifacts(final['model_dir'], artifact_path='model')

        client = mlflow.MlflowClient()
        version = client.create_model_version(
            MODEL_NAME,
            f'{run.info.artifact_uri}/model',
            run_id=run.info.run_id
        ).version


        prod = client.get_model_version_by_alias(MODEL_NAME, 'production')
        reference = float(prod.tags['reference_ndcg10_holdout'])
        ndcg = metrics['blend_ndcg10']
        print('Новая версия:', version)
        print('NDCG@10 смеси:', ndcg, 'эталон:', reference)

        if not final['reduced'] and ndcg >= reference:
            client.set_registered_model_alias(MODEL_NAME, 'production',
                                              version)
            client.set_model_version_tag(MODEL_NAME, version,
                                         'reference_ndcg10_holdout',
                                         str(ndcg))
            print('production теперь версия', version)
        else:
            print('production остаётся версией', prod.version)

        return version

    valid = train('valid')
    metrics = evaluate(valid)
    final = train('final')
    metrics >> final
    register(final, metrics)


retrain_models()
