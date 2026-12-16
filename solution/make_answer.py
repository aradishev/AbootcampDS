import polars as pl

from pipeline import DATA, item_stats, load_catalog, load_hist, load_test

N_BATCHES = 30

top = pl.concat([pl.read_parquet(DATA + f'top10_b{b}.parquet') for b in range(N_BATCHES)])
top = top.with_columns(pl.col('score').cast(pl.Float64))
req = load_test('requests_extra.parquet')

# если кандидатов меньше 10, добиваем популярным в группе
cat = load_catalog()
ist = item_stats(0)
pop = cat.join(ist.select('item_id', 'it_m3', 'it_v1'), on='item_id')
pop = pop.with_columns((pl.col('it_m3') * 3 + 0.05 * pl.col('it_v1')).alias('pop'))
pop = pop.sort('pop', descending=True).group_by('mc', 'reg', maintain_order=True).head(20)

messaged = load_hist(0).filter(pl.col('ev') == 2).select('user_id', 'item_id').unique().collect()

enough = top.group_by('request_id').len().filter(pl.col('len') >= 10).select('request_id')
need = req.join(enough, on='request_id', how='anti')
fill = need.join(pop.select('mc', 'reg', 'item_id'), on=['mc', 'reg'])
fill = fill.filter(pl.col('item_id') != pl.col('anchor_item_id'))
fill = fill.join(messaged, on=['user_id', 'item_id'], how='anti')
fill = fill.select('request_id', 'item_id', pl.lit(-1e9).alias('score'))

recs = pl.concat([top, fill]).unique(['request_id', 'item_id'], keep='first')
recs = recs.sort('score', descending=True).group_by('request_id', maintain_order=True).head(10)
recs = recs.group_by('request_id', maintain_order=True).agg(pl.col('item_id').cast(pl.String).str.join(' ').alias('item_ids'))

answer_extra = req.select('request_id').join(recs, on='request_id', how='left')
answer_extra = answer_extra.with_columns(pl.col('item_ids').fill_null(''))
answer_extra.write_csv('answer_extra.csv')

test_ids = pl.read_parquet(DATA + 'requests.parquet').select('request_id')
answer = test_ids.join(answer_extra, on='request_id', how='left').with_columns(pl.col('item_ids').fill_null(''))
answer.write_csv('answer.csv')

print('answer_extra:', answer_extra.height, 'answer:', answer.height, 'filled with popular:', need.height)
