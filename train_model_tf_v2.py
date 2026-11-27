import numpy as np
import os
# ⭐ DISABILITA COMPLETAMENTE GPU/DirectML
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'
os.environ['CUDA_VISIBLE_DEVICES'] = '-1'
os.environ['TF_DIRECTML_VISIBLE_DEVICES'] = ''  # ⭐ Specifico per DirectML
os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'       # ⭐ Disabilita oneDNN
import tensorflow as tf
from tensorflow.keras import layers, models
print(f"[INFO] TensorFlow version: {tf.__version__}")
print(f"[INFO] Available devices: {tf.config.list_physical_devices()}")

# Verifica che NON ci siano GPU
gpus = tf.config.list_physical_devices('GPU')
if gpus:
    print(f"[WARNING] GPUs found: {gpus}")
    tf.config.set_visible_devices([], 'GPU')
    print("[INFO] GPUs disabled")

print("[INFO] Using CPU only")

from sklearn.model_selection import train_test_split

try:
    tf.keras.mixed_precision.set_global_policy('mixed_float16')
    print("✅ Mixed Precision Abilitata (FP16). L'addestramento sarà più veloce.")
except Exception as e:
    print(f"⚠️ Attenzione: Impossibile abilitare Mixed Precision. {e}")

DATASET_NPZ = r"C:\Users\super\Desktop\yarml_v2\dataset\strings_cnn_dataset.npz"
MODEL_OUT = r"C:\Users\super\Desktop\yarml_v2\model\yara_scorer_cnn_v2_2.h5"

MAX_LEN = 128
EMB_DIM = 64
FILTERS = 128
KERNEL = 5

def build_model(vocab_size):
    inp = layers.Input(shape=(MAX_LEN,))
    x = layers.Embedding(vocab_size, EMB_DIM, mask_zero=True)(inp)
    x = layers.Conv1D(FILTERS, KERNEL, activation="relu")(x)
    x = layers.GlobalMaxPooling1D()(x)
    x = layers.Dense(64, activation="relu")(x)
    x = layers.Dropout(0.5)(x)
    out = layers.Dense(1, activation="sigmoid")(x)
    model = models.Model(inp, out)
    model.compile(
        optimizer="adam",
        loss="binary_crossentropy",
        metrics=["accuracy"]
    )
    return model

def main():
    data = np.load(DATASET_NPZ)
    X = data["X"]
    y = data["y"]

    print("X shape:", X.shape)
    print("y shape:", y.shape)
    print("Class balance:", np.bincount(y))

    # vocab_size = max index + 1
    vocab_size = int(X.max()) + 1

    X_train, X_val, y_train, y_val = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    model = build_model(vocab_size)
    model.summary()

    cb = [
        tf.keras.callbacks.EarlyStopping(
            monitor="val_loss", patience=3, restore_best_weights=True
        )
    ]

    print("=== DATASET INFO ===")
    print(f"X_train shape: {X_train.shape}")
    print(f"y_train shape: {y_train.shape}")
    print(f"X_val shape: {X_val.shape}")
    print(f"y_val shape: {y_val.shape}")
    print(f"Train malware: {np.sum(y_train)}")
    print(f"Train goodware: {len(y_train) - np.sum(y_train)}")
    print(f"Val malware: {np.sum(y_val)}")
    print("====================")

    model.fit(
        X_train, y_train,
        batch_size=64,
        epochs=15,
        validation_data=(X_val, y_val),
        callbacks=cb
    )

    model.save(MODEL_OUT)

if __name__ == "__main__":
    main()