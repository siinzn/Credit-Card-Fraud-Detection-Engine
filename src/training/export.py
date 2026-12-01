from src.training.prepare import prepare_data
from src.training.train import train_xgboost
from src.training.constants import FEATURES_DERIVED_PLUS_VELOCITY, MAX_DEPTH,LEARNING_RATE, BLOCK_CUTOFF, REVIEW_CUTOFF
from utils import root_dir
import xgboost as xgb
import numpy as np
import json

if __name__ == "__main__":
    train, val, test, category_mapping = prepare_data()
    result = train_xgboost(
        train=train, 
        val=val,
        features=FEATURES_DERIVED_PLUS_VELOCITY, 
        tuning_params={"max_depth" : MAX_DEPTH, "learning_rate": LEARNING_RATE}
    )

    booster = result["model"].get_booster()
    n = result["best_iteration"] + 1
    best_booster = booster[:n]
    
    json_path = root_dir / "artifacts/model.json"
    json_path.parent.mkdir(parents=True, exist_ok=True)
    
    # Pass the path to save_model()
    best_booster.save_model(json_path)

    #reloading the model
    test_booster = xgb.Booster()
    test_booster.load_model(json_path)
    print(f"Booster: {test_booster.num_boosted_rounds()}")
    dval = xgb.DMatrix(val[FEATURES_DERIVED_PLUS_VELOCITY])
    test_score = test_booster.predict(dval)

    max_diff = np.abs(test_score - result["score"]).max()
    assert max_diff < 1e-6, "saved model.json doesn't match in-memory model"
    print(f"Max Difference: {max_diff}")

    #feature_meta
    model_info = {
        "model_version" : "v1",
        "best_iteration": result["best_iteration"],
        "num_trees": result["best_iteration"] + 1,
        "features": FEATURES_DERIVED_PLUS_VELOCITY,
        "category_map": category_mapping,
        "block_cutoff": BLOCK_CUTOFF,
        "review_cutoff": REVIEW_CUTOFF,
        "rules": [
            "velocity windows are measured on unix_time as [t - window, t)",
            "no history gives secs_since_last = -1 and amt_ratio = 1.0",
            "an earlier mean of 0 gives amt_ratio = 1.0",
            "age = days / 365.25, from trans_date_trans_time minus dob",
            "hour comes from trans_date_trans_time",
            "distance uses the haversine formula with radius 6371 km",
            "unseen category gets -1",
            "windows use unix_time while hour and age use trans_date_trans_time, which is on the shifted 2019 calendar"
        ],
        "note": "scores are not probabilities, due to scale_pos_weight",
        "txn_count_1h": 3600, 
        "txn_count_24h": 86400
    }

    feature_path = root_dir / "artifacts/feature_meta.json"
    with open(feature_path, "w", encoding="utf-8") as f:
        json.dump(model_info, f, indent=2)

    #parity csv

    RAW_COLUMNS = [
        "cc_num", "trans_date_trans_time", "unix_time", "amt",
        "lat", "long", "merch_lat", "merch_long",
        "dob", "category", "city_pop",
    ]

    parity = test.sort_values("unix_time", kind="stable").head(1000).reset_index(drop=True)
    parity = parity[RAW_COLUMNS + FEATURES_DERIVED_PLUS_VELOCITY].copy()
    parity_dmatrix = xgb.DMatrix(parity[FEATURES_DERIVED_PLUS_VELOCITY])
    parity["score"] = test_booster.predict(parity_dmatrix)

    parity_path = root_dir / "artifacts" / "parity.csv"
    parity.to_csv(parity_path, index=False)
    print(f"parity.csv: {len(parity)} rows written")