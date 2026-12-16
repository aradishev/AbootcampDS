import sys

import polars as pl

from pipeline import DATA, DAY, build, make_requests, make_targets, ndcg_recall

day = int(sys.argv[1])
T = -day * DAY
name = 'val' if day == 1 else f'tr{day}'


def pool_recall(cand, tgt):
    hits = cand.join(tgt, on=['request_id', 'item_id'], how='semi').group_by('request_id').len()
    res = tgt.group_by('request_id').agg(pl.len().alias('n_rel'))
    res = res.join(hits, on='request_id', how='left').fill_null(0)
    return round((res['len'] / res['n_rel']).mean(), 4)


req = make_requests(T)
tgt = make_targets(T, req)
print(name, 'requests:', req.height, 'with target:', tgt['request_id'].n_unique())

req = req.join(tgt.select('request_id').unique(), on='request_id', how='semi')
cand = build(T, req)
cand = cand.join(tgt.with_columns(pl.lit(1, pl.Int8).alias('y')), on=['request_id', 'item_id'], how='left')
cand = cand.with_columns(pl.col('y').fill_null(0))

cand.write_parquet(DATA + f'cand_{name}.parquet')
req.write_parquet(DATA + f'req_{name}.parquet')
tgt.write_parquet(DATA + f'tgt_{name}.parquet')

for src in ['src_hist', 'src_vv', 'src_ucv', 'src_vm', 'src_popg', 'src_popl']:
    print(src, pool_recall(cand.filter(pl.col(src) == 1), tgt))
print('pool', pool_recall(cand, tgt))

pred = cand.with_columns(pl.col('h_score').rank('ordinal', descending=True).over('request_id').alias('rank'))
print('heuristic ndcg@10, recall@10:', ndcg_recall(pred, tgt, 10))
print('heuristic recall@100:', ndcg_recall(pred, tgt, 100)[1])
