import polars as pl

events = {'view': 0, 'favorite': 1, 'first_text_message': 2}

hist = pl.scan_parquet('data/history.parquet')
hist = hist.select(
    'user_id',
    'item_id',
    pl.col('event_type').replace_strict(events, return_dtype=pl.Int8).alias('ev'),
    (pl.col('event_time_offset_us') // 1_000_000).cast(pl.Int32).alias('ts'),
    'microcat_id',
    'region_id',
    'location_id',
)
hist.sink_parquet('data/hist.parquet')
