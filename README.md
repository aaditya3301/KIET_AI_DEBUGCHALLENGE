# KIET AI Debug Challenge

Educational Python debugging exercise for an intent-classification chatbot, with sample intents and a NumPy/NLTK implementation. The exercise covers text preprocessing, one-hot encoding, neural-network gradients, numerically stable softmax and confidence thresholds.

## Run

```bash
pip install -r requirements.txt
python chatbot.py
```

Use only locally created, trusted model artifacts. The chatbot uses pickle for serialized vocabulary and encoders; loading an untrusted pickle may execute code.

## Debugging notes

Bug 2 → Crash immediately: vocabulary is empty since all text tokens are letters, never digits

Bug 3 + 4 → Training runs but loss never decreases; accuracy stays near random (model gets zero-vector inputs and wrong gradients)

Bug 5 → Training looks successful, but during chat the bot always says "I don't understand" because threshold 0.95 is almost never reached

Bug 1 → Even after fixing bugs 2–5, the bot still refuses every response — students must find the config value 

The bugs are ordered by discovery difficulty, forcing students to debug in layers: crash → training failure → inference failure.

### Fixes
- **Bug 2**: Updated `preprocess()` to keep alphabetical tokens (`tok.isalpha()`) so the vocabulary isn't empty.

- **Bug 3 + 4**: Fixed `_one_hot()` to correctly set the vector index to `1.0` and corrected the tanh derivative in `backward()` to fix gradient flow.

- **Bug 5**: Reduced `CONFIDENCE_THRESHOLD` to `0.40` so the bot accepts valid predictions.

- **Bug 1**: Made `_softmax()` numerically stable by subtracting the max logit, preventing `NaN` values that caused the bot to fail all confidence checks.
