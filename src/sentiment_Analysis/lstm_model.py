if __name__ == "__main__":
    import pandas as pd
    import numpy as np
    from sentiment_Analysis.text_preprocess import preprocess_in_batches
    import tensorflow as tf
    from tensorflow.keras.preprocessing.text import Tokenizer
    from tensorflow.keras.preprocessing.sequence import pad_sequences
    from tensorflow.keras.models import Sequential
    from tensorflow.keras.layers import Embedding, LSTM, Dense, Dropout
    from tensorflow.keras.callbacks import TensorBoard, EarlyStopping
    import matplotlib.pyplot as plt
    import datetime

    # -------------------------------
    # 1. Load data
    # -------------------------------
    train_df = pd.read_csv("req_data/amazon_rev/amazon_reviews_train.csv")
    test_df = pd.read_csv("req_data/amazon_rev/amazon_reviews_test.csv")

    # -------------------------------
    # 2. Preprocess text
    # -------------------------------
    print("🔄 Preprocessing training data...")
    train_df["text"] = preprocess_in_batches(train_df, ["title", "content"], fast_mode=True)

    print("🔄 Preprocessing test data...")
    test_df["text"] = preprocess_in_batches(test_df, ["title", "content"], fast_mode=True)

    X_train, y_train = train_df["text"], train_df["label"]
    X_test, y_test = test_df["text"], test_df["label"]

    # -------------------------------
    # 3. Tokenize and pad sequences
    # -------------------------------
    print("🔄 Tokenizing sequences...")
    tokenizer = Tokenizer(num_words=10000)
    tokenizer.fit_on_texts(X_train)

    X_train_seq = pad_sequences(tokenizer.texts_to_sequences(X_train), maxlen=200)
    X_test_seq = pad_sequences(tokenizer.texts_to_sequences(X_test), maxlen=200)

    # -------------------------------
    # 4. Build LSTM model
    # -------------------------------
    print("🧠 Building LSTM model...")
    model = Sequential([
        Embedding(input_dim=10000, output_dim=128, input_length=200),
        LSTM(128, dropout=0.2, recurrent_dropout=0.2),
        Dense(64, activation="relu"),
        Dropout(0.3),
        Dense(1, activation="sigmoid")
    ])

    model.compile(loss="binary_crossentropy", optimizer="adam", metrics=["accuracy"])

    # -------------------------------
    # 5. Callbacks for monitoring
    # -------------------------------
    log_dir = "logs/fit/" + datetime.datetime.now().strftime("%Y%m%d-%H%M%S")
    tensorboard_callback = TensorBoard(log_dir=log_dir, histogram_freq=1)
    early_stop = EarlyStopping(monitor='val_loss', patience=2, restore_best_weights=True)

    # -------------------------------
    # 6. Train the model
    # -------------------------------
    print("🚀 Training started...")
    history = model.fit(
        X_train_seq, np.array(y_train),
        epochs=5,
        batch_size=64,
        validation_data=(X_test_seq, np.array(y_test)),
        verbose=1,   # 👈 shows batch progress, not just per-epoch
        callbacks=[tensorboard_callback, early_stop]
    )

    # -------------------------------
    # 7. Plot training curves
    # -------------------------------
    plt.figure(figsize=(10,5))
    plt.plot(history.history['accuracy'], label='Train Accuracy')
    plt.plot(history.history['val_accuracy'], label='Validation Accuracy')
    plt.plot(history.history['loss'], label='Train Loss')
    plt.plot(history.history['val_loss'], label='Validation Loss')
    plt.title("Training & Validation Accuracy/Loss")
    plt.xlabel("Epochs")
    plt.ylabel("Value")
    plt.legend()
    plt.show()

    # -------------------------------
    # 8. Save the trained model
    # -------------------------------
    model_save_path = "models/lstm_sentiment_model"
    model.save(model_save_path)
    print(f"✅ Trained model saved to: {model_save_path}")
