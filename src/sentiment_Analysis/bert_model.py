import pandas as pd
import tensorflow as tf
from sentiment_Analysis.text_preprocess import clean_text
from transformers import BertTokenizer, TFBertForSequenceClassification
from tensorflow.keras.optimizers import Adam

# Load data
train_df = pd.read_csv("req_data/amazon_rev/amazon_reviews_train.csv")
test_df = pd.read_csv("req_data/amazon_rev/amazon_reviews_test.csv")
# Preprocess
train_df["text"] = (train_df["title"].astype(str) + " " + train_df["content"].astype(str)).apply(clean_text)
test_df["text"] = (test_df["title"].astype(str) + " " + test_df["content"].astype(str)).apply(clean_text)

X_train, y_train = train_df["text"], train_df["label"]
X_test, y_test = test_df["text"], test_df["label"]

# Tokenizer
tokenizer = BertTokenizer.from_pretrained("bert-base-uncased")

def encode_data(texts, labels, max_len=200):
    encodings = tokenizer(texts.tolist(), truncation=True, padding=True, max_length=max_len)
    dataset = tf.data.Dataset.from_tensor_slices((dict(encodings), labels))
    return dataset

train_dataset = encode_data(X_train, y_train).batch(16)
test_dataset = encode_data(X_test, y_test).batch(16)

# Model
model = TFBertForSequenceClassification.from_pretrained("bert-base-uncased", num_labels=2)

optimizer = Adam(learning_rate=2e-5)
model.compile(optimizer=optimizer, loss=model.compute_loss, metrics=["accuracy"])

# Train
model.fit(train_dataset, validation_data=test_dataset, epochs=2)

# Evaluate
print(" BERT Results:")
model.evaluate(test_dataset)
