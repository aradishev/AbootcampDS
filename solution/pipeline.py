import os

import numpy as np
import polars as pl

DATA = './data/'
DAY = 86400

TOP_HIST = 60
TOP_COVIS = 60
TOP_POP = 40
LAST_N = 10
POOL = 200


def load_catalog():
    cat = pl.read_parquet(DATA + 'catalog.parquet')
    return cat.rename({'microcat_id': 'mc', 'region_id': 'reg', 'location_id': 'loc'})


def load_hist(T):
    h = pl.scan_parquet(DATA + 'hist.parquet').filter(pl.col('ts') < T)
    return h.rename({'microcat_id': 'mc', 'region_id': 'reg', 'location_id': 'loc'})


def top_k(df, by, score, k):
    return df.sort(score, descending=True).group_by(by, maintain_order=True).head(k)


def make_requests(T):
    cat = load_catalog()
    views = load_hist(T).filter((pl.col('ev') == 0) & (pl.col('ts') >= T - 6 * 3600))
    views = views.select('user_id', 'item_id', 'ts').collect()
    views = views.join(cat.select('item_id', 'mc', 'reg'), on='item_id')

    req = views.sort('ts', 'item_id', descending=True).group_by('user_id', 'mc', 'reg').first()
    return req.select(
        pl.format('r_{}_{}', 'user_id', 'item_id').alias('request_id'),
        'user_id',
        pl.col('item_id').alias('anchor_item_id'),
        pl.col('ts').alias('anchor_ts'),
        'mc',
        'reg',
    )


def make_targets(T, req):
    cat = load_catalog()
    msgs = pl.scan_parquet(DATA + 'hist.parquet').filter(pl.col('ev') == 2)
    before = msgs.filter(pl.col('ts') < T).select('user_id', 'item_id').unique()
    after = msgs.filter((pl.col('ts') >= T) & (pl.col('ts') < T + DAY)).select('user_id', 'item_id').unique()
    after = after.join(before, on=['user_id', 'item_id'], how='anti').collect()
    after = after.join(cat.select('item_id', 'mc', 'reg'), on='item_id')

    tgt = req.join(after, on=['user_id', 'mc', 'reg'])
    tgt = tgt.filter(pl.col('item_id') != pl.col('anchor_item_id'))
    return tgt.select('request_id', 'item_id')


def load_test(name):
    cat = load_catalog()
    req = pl.read_parquet(DATA + name)
    req = req.with_columns((pl.col('anchor_view_offset_us') // 1_000_000).cast(pl.Int32).alias('anchor_ts'))
    req = req.drop('anchor_view_offset_us')
    return req.join(cat.select(pl.col('item_id').alias('anchor_item_id'), 'mc', 'reg'), on='anchor_item_id')


def item_stats(T):
    path = DATA + f'item_stats_{T}.parquet'
    if os.path.exists(path):
        return pl.read_parquet(path)

    aggs = []
    for ev, name in [(0, 'v'), (1, 'f'), (2, 'm')]:
        for d in [1, 3, 7, 28]:
            cond = (pl.col('ev') == ev) & (pl.col('ts') >= T - d * DAY)
            aggs.append(cond.sum().cast(pl.Int32).alias(f'it_{name}{d}'))
    aggs.append(pl.col('ts').min().alias('first_ts'))
    aggs.append(pl.col('ts').max().alias('last_ts'))
    aggs.append(pl.col('user_id').n_unique().cast(pl.Int32).alias('it_users'))

    s = load_hist(T).group_by('item_id').agg(aggs).collect(engine='streaming')
    s = s.with_columns(
        ((T - pl.col('first_ts')) / 3600).cast(pl.Float32).alias('it_age_h'),
        ((T - pl.col('last_ts')) / 3600).cast(pl.Float32).alias('it_since_last_h'),
        (pl.col('it_m28') / (pl.col('it_v28') + 5)).cast(pl.Float32).alias('it_m2v'),
        (pl.col('it_f28') / (pl.col('it_v28') + 5)).cast(pl.Float32).alias('it_f2v'),
        (pl.col('it_m3') / (pl.col('it_v3') + 5)).cast(pl.Float32).alias('it_m2v_3'),
    )
    s = s.drop('first_ts', 'last_ts')
    s.write_parquet(path)
    return s


def covis_view_view(T, left, max_step=5, days=21):
    views = load_hist(T).filter((pl.col('ev') == 0) & (pl.col('ts') >= T - days * DAY))
    users = views.join(left.lazy(), on='item_id', how='semi').select('user_id').unique()
    views = views.join(users, on='user_id', how='semi')
    views = views.group_by('user_id', 'item_id').agg(pl.col('ts').max(), pl.col('mc').first(), pl.col('reg').first())
    views = views.sort('user_id', 'mc', 'reg', 'ts', 'item_id').collect(engine='streaming')
    views = views.with_columns((-(T - pl.col('ts')) / (7 * DAY)).exp().cast(pl.Float32).alias('w'))

    # после сортировки соседние строки это соседние просмотры одного юзера
    parts = []
    for k in range(1, max_step + 1):
        for step in [k, -k]:
            p = views.with_columns(
                pl.col('item_id').shift(step).alias('nb_item'),
                pl.col('user_id').shift(step).alias('nb_user'),
                pl.col('mc').shift(step).alias('nb_mc'),
                pl.col('reg').shift(step).alias('nb_reg'),
            )
            p = p.filter(
                (pl.col('nb_user') == pl.col('user_id'))
                & (pl.col('nb_mc') == pl.col('mc'))
                & (pl.col('nb_reg') == pl.col('reg'))
            )
            p = p.join(left, on='item_id', how='semi')
            parts.append(p.select(pl.col('item_id').alias('a'), pl.col('nb_item').alias('item_id'), (pl.col('w') / k).alias('w')))
    del views

    pairs = pl.concat(parts)
    return pairs.group_by('a', 'item_id').agg(pl.col('w').sum().alias('cv_vv'), pl.len().cast(pl.Int32).alias('cv_vv_n'))


def covis_view_message(T, anchors, window=3 * DAY):
    h = load_hist(T)
    msgs = h.filter(pl.col('ev') == 2).select('user_id', 'mc', 'reg', pl.col('item_id').alias('b'), pl.col('ts').alias('msg_ts'))
    seen = h.filter(pl.col('ev') <= 1).join(anchors.lazy(), on='item_id', how='semi')
    seen = seen.group_by('user_id', 'item_id').agg(pl.col('ts').min(), pl.col('mc').first(), pl.col('reg').first())

    pairs = seen.join(msgs, on=['user_id', 'mc', 'reg'])
    pairs = pairs.filter(
        (pl.col('ts') < pl.col('msg_ts'))
        & (pl.col('msg_ts') - pl.col('ts') < window)
        & (pl.col('b') != pl.col('item_id'))
    )
    pairs = pairs.with_columns((-(T - pl.col('msg_ts')) / (10 * DAY)).exp().cast(pl.Float32).alias('w'))
    pairs = pairs.group_by(pl.col('item_id').alias('a'), pl.col('b').alias('item_id'))
    pairs = pairs.agg(pl.col('w').sum().alias('cv_vm'), pl.len().cast(pl.Int32).alias('cv_vm_n'))
    return pairs.collect(engine='streaming')


def filled(name):
    return pl.col(name).fill_null(0).cast(pl.Float32)


def heuristic_score():
    return (
        3 * filled('cv_vm') + filled('cv_vv') + 0.5 * filled('ucv')
        + 2 * filled('u_nf') + 0.5 * filled('u_nv').clip(0, 5)
        + 0.3 * filled('it_m3').log1p() + 0.2 * filled('same_loc') + 0.1 * filled('it_v1').log1p()
        - 0.02 * filled('u_since_last_h').clip(0, 200)
    )


def build(T, req):
    cat = load_catalog()
    h = load_hist(T).join(req.select('user_id').unique().lazy(), on='user_id', how='semi')

    ui = h.group_by('user_id', 'item_id').agg(
        (pl.col('ev') == 0).sum().cast(pl.Int32).alias('u_nv'),
        (pl.col('ev') == 1).sum().cast(pl.Int32).alias('u_nf'),
        (pl.col('ev') == 2).sum().cast(pl.Int32).alias('u_nm'),
        pl.col('ts').max().alias('u_last'),
        pl.col('ts').min().alias('u_first'),
        pl.col('mc').first(),
        pl.col('reg').first(),
    ).collect(engine='streaming')
    messaged = ui.filter(pl.col('u_nm') > 0).select('user_id', 'item_id')
    ui = ui.filter(pl.col('u_nm') == 0).drop('u_nm')

    uf = h.group_by('user_id').agg(
        (pl.col('ev') == 0).sum().cast(pl.Int32).alias('us_nv'),
        (pl.col('ev') == 2).sum().cast(pl.Int32).alias('us_nm'),
        (pl.col('ev') == 1).sum().cast(pl.Int32).alias('us_nf'),
        ((pl.col('ev') == 0) & (pl.col('ts') >= T - DAY)).sum().cast(pl.Int32).alias('us_nv1d'),
    ).collect(engine='streaming')

    ugf = h.group_by('user_id', 'mc', 'reg').agg(
        (pl.col('ev') == 0).sum().cast(pl.Int32).alias('ug_nv'),
        (pl.col('ev') == 2).sum().cast(pl.Int32).alias('ug_nm'),
        pl.col('item_id').n_unique().cast(pl.Int32).alias('ug_items'),
        ((pl.col('ev') == 0) & (pl.col('ts') >= T - 6 * 3600)).sum().cast(pl.Int32).alias('ug_nv6h'),
    ).collect(engine='streaming')

    ulf = h.filter(pl.col('ev') <= 1).group_by('user_id', 'mc', 'reg', 'loc').agg(pl.len().cast(pl.Int32).alias('ul_n'))
    ulf = ulf.collect(engine='streaming')
    ulf = ulf.with_columns((pl.col('ul_n') / pl.col('ul_n').sum().over('user_id', 'mc', 'reg')).cast(pl.Float32).alias('ul_share'))
    ulf = ulf.rename({'loc': 'i_loc'})

    recent = req.select('request_id', 'user_id', 'mc', 'reg', 'anchor_item_id')
    recent = recent.join(ui.select('user_id', 'item_id', 'mc', 'reg', 'u_last', 'u_nf'), on=['user_id', 'mc', 'reg'])
    recent = recent.filter(pl.col('item_id') != pl.col('anchor_item_id'))
    recent = top_k(recent, 'request_id', 'u_last', LAST_N)
    recent = recent.with_columns(pl.col('u_last').rank('ordinal', descending=True).over('request_id').alias('pos'))
    recent = recent.select('request_id', pl.col('item_id').alias('src_item'), 'pos', 'u_nf')

    anchors = req.select(pl.col('anchor_item_id').alias('item_id')).unique()
    left = pl.concat([anchors, recent.select(pl.col('src_item').alias('item_id'))]).unique()
    vv = covis_view_view(T, left)
    vm = covis_view_message(T, anchors)
    ist = item_stats(T)

    pop = cat.join(ist.select('item_id', 'it_m3', 'it_m7', 'it_v1', 'it_v3'), on='item_id')
    pop = pop.with_columns((pl.col('it_m3') * 3 + pl.col('it_m7') + 0.05 * pl.col('it_v1') + 0.02 * pl.col('it_v3')).alias('pop'))
    pop_g = top_k(pop, ['mc', 'reg'], 'pop', TOP_POP).select('mc', 'reg', 'item_id')
    pop_l = top_k(pop, ['mc', 'loc'], 'pop', TOP_POP).select('mc', pl.col('loc').alias('a_loc'), 'item_id')

    req = req.join(cat.select(pl.col('item_id').alias('anchor_item_id'), pl.col('loc').alias('a_loc')), on='anchor_item_id', how='left')

    c_hist = req.select('request_id', 'user_id', 'mc', 'reg').join(ui.select('user_id', 'item_id', 'mc', 'reg', 'u_last'), on=['user_id', 'mc', 'reg'])
    c_hist = top_k(c_hist, 'request_id', 'u_last', TOP_HIST)

    ra = req.select('request_id', 'anchor_item_id')
    c_vv = top_k(ra.join(vv, left_on='anchor_item_id', right_on='a'), 'request_id', 'cv_vv', TOP_COVIS)
    c_vm = top_k(ra.join(vm, left_on='anchor_item_id', right_on='a'), 'request_id', 'cv_vm', TOP_COVIS)

    ucv = req.select('request_id').join(recent, on='request_id')
    ucv = ucv.join(vv, left_on='src_item', right_on='a')
    ucv = ucv.group_by('request_id', 'item_id').agg(
        (pl.col('cv_vv') / (pl.col('pos') + 1).sqrt() * (1 + pl.col('u_nf'))).sum().alias('ucv'),
        pl.len().cast(pl.Int32).alias('ucv_n'),
    )
    c_ucv = top_k(ucv, 'request_id', 'ucv', TOP_COVIS)

    c_popg = req.select('request_id', 'mc', 'reg').join(pop_g, on=['mc', 'reg'])
    c_popl = req.select('request_id', 'mc', 'a_loc').join(pop_l, on=['mc', 'a_loc'])

    parts = [
        c_hist.select('request_id', 'item_id', pl.lit(1, pl.Int8).alias('src_hist')),
        c_vv.select('request_id', 'item_id', pl.lit(1, pl.Int8).alias('src_vv')),
        c_ucv.select('request_id', 'item_id', pl.lit(1, pl.Int8).alias('src_ucv')),
        c_vm.select('request_id', 'item_id', pl.lit(1, pl.Int8).alias('src_vm')),
        c_popg.select('request_id', 'item_id', pl.lit(1, pl.Int8).alias('src_popg')),
        c_popl.select('request_id', 'item_id', pl.lit(1, pl.Int8).alias('src_popl')),
    ]
    cand = pl.concat(parts, how='diagonal').group_by('request_id', 'item_id').agg(pl.all().max())
    cand = cand.with_columns(pl.all().exclude('request_id', 'item_id').fill_null(0))

    cand = cand.join(req, on='request_id')
    cand = cand.join(cat.select('item_id', pl.col('mc').alias('i_mc'), pl.col('reg').alias('i_reg'), pl.col('loc').alias('i_loc')), on='item_id')
    cand = cand.filter(
        (pl.col('i_mc') == pl.col('mc'))
        & (pl.col('i_reg') == pl.col('reg'))
        & (pl.col('item_id') != pl.col('anchor_item_id'))
    )
    cand = cand.join(messaged, on=['user_id', 'item_id'], how='anti')

    a_ist = ist.select(
        pl.col('item_id').alias('anchor_item_id'),
        pl.col('it_v7').alias('a_it_v7'),
        pl.col('it_m7').alias('a_it_m7'),
        pl.col('it_users').alias('a_it_users'),
    )
    cand = cand.join(vv, left_on=['anchor_item_id', 'item_id'], right_on=['a', 'item_id'], how='left')
    cand = cand.join(vm, left_on=['anchor_item_id', 'item_id'], right_on=['a', 'item_id'], how='left')
    cand = cand.join(ucv, on=['request_id', 'item_id'], how='left')
    cand = cand.join(ui.select('user_id', 'item_id', 'u_nv', 'u_nf', 'u_last', 'u_first'), on=['user_id', 'item_id'], how='left')
    cand = cand.join(ist, on='item_id', how='left')
    cand = cand.join(a_ist, on='anchor_item_id', how='left')
    cand = cand.join(uf, on='user_id', how='left')
    cand = cand.join(ulf, on=['user_id', 'mc', 'reg', 'i_loc'], how='left')
    cand = cand.join(ugf, on=['user_id', 'mc', 'reg'], how='left')

    a_users = pl.col('a_it_users').cast(pl.Float32) + 10
    cand = cand.with_columns(
        (pl.col('i_loc') == pl.col('a_loc')).cast(pl.Int8).alias('same_loc'),
        ((T - pl.col('u_last')) / 3600).cast(pl.Float32).alias('u_since_last_h'),
        ((T - pl.col('u_first')) / 3600).cast(pl.Float32).alias('u_since_first_h'),
        ((T - pl.col('anchor_ts')) / 3600).cast(pl.Float32).alias('anchor_age_h'),
        (pl.col('cv_vv') / a_users).alias('cv_vv_norm'),
        (pl.col('cv_vm') / a_users).alias('cv_vm_norm'),
        (pl.col('cv_vv') / (pl.col('it_users').cast(pl.Float32) + 10).sqrt()).alias('cv_vv_pop'),
        ((pl.col('it_v1') + 1) / (pl.col('it_v7') + 7)).cast(pl.Float32).alias('it_trend'),
        pl.col('ul_share').fill_null(0),
    )
    cand = cand.drop('u_last', 'u_first', 'i_mc', 'i_reg', 'i_loc', 'a_loc')

    cand = cand.with_columns(
        pl.col('it_m3').rank('dense', descending=True).over('request_id').cast(pl.Int32).alias('rk_m3'),
        pl.col('it_v1').rank('dense', descending=True).over('request_id').cast(pl.Int32).alias('rk_v1'),
        pl.col('cv_vv').rank('dense', descending=True).over('request_id').cast(pl.Int32).alias('rk_vv'),
        pl.col('cv_vm').rank('dense', descending=True).over('request_id').cast(pl.Int32).alias('rk_vm'),
        pl.len().over('request_id').cast(pl.Int32).alias('n_cand'),
    )

    cand = cand.with_columns(heuristic_score().alias('h_score'))
    return top_k(cand, 'request_id', 'h_score', POOL)


def ndcg_recall(pred, tgt, k=10):
    hits = pred.filter(pl.col('rank') <= k).join(tgt, on=['request_id', 'item_id'], how='semi')
    hits = hits.with_columns((1 / (pl.col('rank') + 1).log(2)).alias('gain'))
    dcg = hits.group_by('request_id').agg(pl.col('gain').sum().alias('dcg'), pl.len().alias('n_hit'))

    res = tgt.group_by('request_id').agg(pl.len().alias('n_rel'))
    res = res.join(dcg, on='request_id', how='left').fill_null(0)

    ideal = np.cumsum(1 / np.log2(np.arange(2, k + 2)))
    m = res['n_rel'].clip(upper_bound=k).to_numpy()
    ndcg = res['dcg'].to_numpy() / ideal[m - 1]
    recall = res['n_hit'] / res['n_rel']
    return float(ndcg.mean()), float(recall.mean())
