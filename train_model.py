import pandas as pd
import numpy as np
import tensorflow as tf
from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Embedding, LSTM, Dense, Bidirectional, Dropout
import pickle
import os

# --- SETUP ---
# Suppress warnings for cleaner output
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'

print("⏳ Loading dataset...")
# 1. READ DATA
try:
    data = pd.read_csv('dataset.csv')
    # Check if data loaded correctly
    print(f"✅ Dataset loaded! Found {len(data)} examples.")
except FileNotFoundError:
    print("❌ Error: 'dataset.csv' not found. Please run generate_data.py first.")
    exit()

# 2. PREPROCESSING
# We need to make sure everything is lowercase strings
data['text'] = data['text'].astype(str).str.lower()

# 3. TOKENIZATION (Converting Words -> Numbers)
vocab_size = 2000   # Vocabulary size (top 2000 words)
max_length = 20     # Max words in a sentence
oov_tok = "<OOV>"   # Token for unknown words

print("🔠 Tokenizing text...")
tokenizer = Tokenizer(num_words=vocab_size, oov_token=oov_tok)
tokenizer.fit_on_texts(data['text'])

# Convert text to sequences of numbers
sequences = tokenizer.texts_to_sequences(data['text'])
padded = pad_sequences(sequences, maxlen=max_length, padding='post')

# 4. DEFINE THE MODEL ARCHITECTURE (Bi-LSTM)
print("🧠 Building the model...")
model = Sequential([
    # Layer 1: Embedding (Converts numbers to vectors)
    Embedding(vocab_size, 16, input_length=max_length),
    
    # Layer 2: Bi-LSTM (Reads context left-to-right AND right-to-left)
    Bidirectional(LSTM(32)),
    
    # Layer 3: Dropout (Prevents overfitting/memorizing)
    Dropout(0.2),
    
    # Layer 4: Dense (The Thinking Layer)
    Dense(16, activation='relu'),
    
    # Layer 5: Output (0=Happy, 1=Sad, 2=Risk)
    Dense(3, activation='softmax')
])

# 5. COMPILE
model.compile(loss='sparse_categorical_crossentropy', optimizer='adam', metrics=['accuracy'])
model.summary()

# 6. TRAIN (TEACHING THE BRAIN)
print("\n🚀 Starting training... (This may take a minute)")
# We train for 20 epochs (iterations over the dataset)
history = model.fit(padded, data['label'], epochs=20, verbose=1)

# 7. SAVE ARTIFACTS
print("\n💾 Saving model files...")
model.save("mental_health_model.h5")

# Save the tokenizer so the bot knows the same vocabulary
with open('tokenizer.pickle', 'wb') as handle:
    pickle.dump(tokenizer, handle, protocol=pickle.HIGHEST_PROTOCOL)

print("\n🎉 SUCCESS! Model trained and saved as 'mental_health_model.h5'")