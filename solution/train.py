import lightgbm as lgb
import polars as pl

from pipeline import DATA, ndcg_recall

TRAIN = ['tr2', 'tr3', 'tr4', 'tr5', 'tr6']
NOT_FEATURES = ['request_id', 'item_id', 'user_id', 'anchor_item_id', 'anchor_ts', 'mc', 'reg', 'y', 'split']

params = {
    'objective': 'lambdarank',
    'metric': 'ndcg',
    'eval_at': [10],
    'learning_rate': 0.03,
    'num_leaves': 31,
    'min_data_in_leaf': 200,
    'lambda_l2': 10,
    'feature_fraction': 0.8,
    'bagging_fraction': 0.8,
    'bagging_freq': 1,
    'lambdarank_truncation_level': 20,
    'verbose': -1,
}


def load(names):
    parts = []
    for name in names:
        df = pl.read_parquet(DATA + f'cand_{name}.parquet')
        df = df.with_columns(pl.lit(name).alias('split'))
        parts.append(df)
    return pl.concat(parts, how='diagonal').sort('split', 'request_id')


def to_numpy(df, features):
    X = df.select(pl.col(features).cast(pl.Float32)).to_numpy()
    y = df['y'].to_numpy()
    group = df.group_by('split', 'request_id', maintain_order=True).len()['len'].to_numpy()
    return X, y, group


train = load(TRAIN)
val = load(['val'])
features = [c for c in train.columns if c not in NOT_FEATURES]

X_tr, y_tr, g_tr = to_numpy(train, features)
X_val, y_val, g_val = to_numpy(val, features)
del train

d_tr = lgb.Dataset(X_tr, y_tr, group=g_tr, feature_name=features)
d_val = lgb.Dataset(X_val, y_val, group=g_val, reference=d_tr)
model = lgb.train(params, d_tr, 1500, valid_sets=[d_val], callbacks=[lgb.early_stopping(100), lgb.log_evaluation(100)])

tgt = pl.read_parquet(DATA + 'tgt_val.parquet')
pred = val.select('request_id', 'item_id').with_columns(pl.Series('score', model.predict(X_val)))
pred = pred.with_columns(pl.col('score').rank('ordinal', descending=True).over('request_id').alias('rank'))
print('val ndcg@10, recall@10:', ndcg_recall(pred, tgt, 10))
print('val recall@100:', ndcg_recall(pred, tgt, 100)[1])

imp = pl.DataFrame({'feature': features, 'gain': model.feature_importance('gain')})
print(imp.sort('gain', descending=True).head(15))

del X_tr, X_val, d_tr, d_val, val

full = load(TRAIN + ['val'])
X, y, group = to_numpy(full, features)
del full

n_rounds = int(model.best_iteration * 1.1)
final = lgb.train(params, lgb.Dataset(X, y, group=group, feature_name=features), n_rounds)
final.save_model(DATA + 'model_final.txt')
print('final model rounds:', n_rounds)
