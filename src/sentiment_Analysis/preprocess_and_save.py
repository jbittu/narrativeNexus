import pandas as pd
from text_preprocess import preprocess_in_batches

if __name__ == "__main__":
    # Load raw data
    train_df = pd.read_csv("req_data/amazon_rev/amazon_reviews_train.csv")
    test_df = pd.read_csv("req_data/amazon_rev/amazon_reviews_test.csv")

    # Preprocess
    print("🔄 Preprocessing training data...")
    train_df["clean_text"] = preprocess_in_batches(train_df, ["title", "content"], fast_mode=True)

    print("🔄 Preprocessing test data...")
    test_df["clean_text"] = preprocess_in_batches(test_df, ["title", "content"], fast_mode=True)

    # Save processed versions
    train_df[["clean_text", "label"]].to_csv("req_data/amazon_rev/processed_train.csv", index=False)
    test_df[["clean_text", "label"]].to_csv("req_data/amazon_rev/processed_test.csv", index=False)

    print("✅ Preprocessed data saved in:")
    print("   - req_data/amazon_rev/processed_train.csv")
    print("   - req_data/amazon_rev/processed_test.csv")
