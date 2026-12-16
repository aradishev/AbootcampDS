import os
import sys

import lightgbm as lgb
import polars as pl

from pipeline import DATA, build, load_test

N_BATCHES = 30

batch = int(sys.argv[1])
path = DATA + f'top10_b{batch}.parquet'
if os.path.exists(path):
    sys.exit()

model = lgb.Booster(model_file=DATA + 'model_final.txt')
features = model.feature_name()

req = load_test('requests_extra.parquet')
req = req.filter(pl.col('user_id').hash(42) % N_BATCHES == batch)

cand = build(0, req)
X = cand.select(pl.col(features).cast(pl.Float32)).to_numpy()
cand = cand.select('request_id', 'item_id').with_columns(pl.Series('score', model.predict(X)))

top = cand.sort('score', descending=True).group_by('request_id', maintain_order=True).head(10)
top.write_parquet(path)
print(batch, req.height, cand.height)
