RAW_FEATURES = [
    'amt', 'city_pop', 'lat', 'long', 'merch_lat', 'merch_long'
]

FEATURES_RAW_PLUS_DERIVED = [
    'amt', 'city_pop', 'lat', 'long', 'merch_lat', 'merch_long',
    'category_code', 'amt_log', 'hour_sin', 'hour_cos', 'dist_km', 'age'
]

FEATURES_DERIVED_ONLY = [
    'category_code', 'amt_log', 'hour_sin', 'hour_cos', 'dist_km', 'age'
]

FEATURES_DERIVED_PLUS_VELOCITY = FEATURES_DERIVED_ONLY + [
    'secs_since_last', 'amt_ratio', 'txn_count_1h', 'txn_count_24h'
]

MAX_DEPTH = 6
LEARNING_RATE = 0.2
BLOCK_CUTOFF =  0.84 
REVIEW_CUTOFF = 0.62