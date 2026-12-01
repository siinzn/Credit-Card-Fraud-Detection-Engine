from utils import root_dir, load_dataset
from src.training.dataset import temporal_split
from src.training.features import add_features, apply_category_map, build_category_map, add_velocity_features


def prepare_data():
    test_file_path = root_dir / "data" / "raw" / "fraudTest.csv"
    combined_dataset_path = root_dir / "data" / "raw" / "fraud_combined.csv"
    
    test_df = load_dataset(filepath=test_file_path)
    combined_dataset = load_dataset(filepath=combined_dataset_path)
    combined_dataset = add_features(combined_dataset)
    combined_dataset = add_velocity_features(df=combined_dataset)
    train, val, test = temporal_split(test_df=test_df, combined_df=combined_dataset)
    category_mapping = build_category_map(train)
    train = apply_category_map(train, category_mapping)
    val = apply_category_map(val, category_mapping)
    test = apply_category_map(test, category_mapping)
    return train, val, test, category_mapping

