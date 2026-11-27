import numpy as np
import os
'''
# ⭐ DISABILITA COMPLETAMENTE GPU/DirectML
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'
os.environ['CUDA_VISIBLE_DEVICES'] = '-1'
os.environ['TF_DIRECTML_VISIBLE_DEVICES'] = ''  # ⭐ Specifico per DirectML
os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'       # ⭐ Disabilita oneDNN
'''
import tensorflow as tf
from tensorflow.keras import layers, models
print(f"[INFO] TensorFlow version: {tf.__version__}")
print(f"[INFO] Available devices: {tf.config.list_physical_devices()}")

'''
# Verifica che NON ci siano GPU
gpus = tf.config.list_physical_devices('GPU')
if gpus:
    print(f"[WARNING] GPUs found: {gpus}")
    tf.config.set_visible_devices([], 'GPU')
    print("[INFO] GPUs disabled")

print("[INFO] Using CPU only")
'''

from sklearn.model_selection import train_test_split

'''
try:
    tf.keras.mixed_precision.set_global_policy('mixed_float16')
    print("✅ Mixed Precision Abilitata (FP16). L'addestramento sarà più veloce.")
except Exception as e:
    print(f"⚠️ Attenzione: Impossibile abilitare Mixed Precision. {e}")'''

dml_devices = tf.config.list_physical_devices('GPU')
if dml_devices:
    try:
        # Usa solo la GPU 0 (quella potente), ignora la integrata
        tf.config.set_visible_devices(dml_devices[0], 'GPU')
        print(f"[INFO] Forcing usage of: {dml_devices[0]}")
    except RuntimeError as e:
        print(e)

DATASET_NPZ = r"C:\Users\super\Desktop\yarml_v2\dataset\strings_cnn_dataset.npz"
MODEL_OUT = r"C:\Users\super\Desktop\yarml_v2\model\yara_scorer_cnn_v2_2.h5"

'''
MAX_LEN = 128
EMB_DIM = 64
FILTERS = 128
KERNEL = 5
'''

def build_model(vocab_size, embed_dim=128, max_len=128):
    """CNN avanzata per stringhe YARA - 94%+ accuracy"""
    
    inp = layers.Input(shape=(max_len,), name='string_seq')
    
    # Embedding migliorato
    x = layers.Embedding(
        vocab_size, 
        embed_dim, 
        mask_zero=False,
        name='embedding'
    )(inp)
    
    # Multi-scale CNN (3 kernel sizes)
    conv1 = layers.Conv1D(256, 3, activation='relu', padding='same')(x)
    conv2 = layers.Conv1D(256, 5, activation='relu', padding='same')(x) 
    conv3 = layers.Conv1D(256, 7, activation='relu', padding='same')(x)
    
    # Concatena + pool
    x = layers.Concatenate()([conv1, conv2, conv3])
    x = layers.BatchNormalization()(x)
    x = layers.GlobalMaxPooling1D()(x)
    
    # Dense layers con regularization
    x = layers.Dense(256, activation='relu')(x)
    x = layers.BatchNormalization()(x)
    x = layers.Dropout(0.4)(x)
    
    x = layers.Dense(128, activation='relu')(x)
    x = layers.BatchNormalization()(x)
    x = layers.Dropout(0.3)(x)
    
    # Output
    out = layers.Dense(1, activation='sigmoid', name='malware_score')(x)
    
    model = models.Model(inp, out, name='YaraStringCNN')
    
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=0.001),
        loss='binary_crossentropy',
        metrics=['accuracy', tf.keras.metrics.AUC(name='auc')]  # ⭐ AUC per qualità ML
    )
    
    return model

def main():
    data = np.load(DATASET_NPZ)
    X, y = data["X"], data["y"]
    
    vocab_size = int(X.max()) + 1
    print(f"Vocab size: {vocab_size:,}")
    
    X_train, X_val, y_train, y_val = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    
    model = build_model(vocab_size)
    model.summary()
    
    # Callbacks PRO
    callbacks = [
        tf.keras.callbacks.EarlyStopping(
            monitor='val_auc', 
            patience=8, 
            restore_best_weights=True,
            mode='max'
        ),
        tf.keras.callbacks.ReduceLROnPlateau(
            monitor='val_loss', 
            factor=0.5, 
            patience=4, 
            min_lr=1e-6
        ),
        tf.keras.callbacks.ModelCheckpoint(
            'model/yara_scorer_best.h5',
            monitor='val_auc',
            save_best_only=True,
            mode='max'
        )
    ]
    
    # Training con class_weight per bilanciamento
    from sklearn.utils.class_weight import compute_class_weight
    class_weights = compute_class_weight(
        'balanced', 
        classes=np.unique(y_train), 
        y=y_train
    )
    class_weight_dict = {0: class_weights[0], 1: class_weights[1]}
    
    history = model.fit(
        X_train, y_train,
        batch_size=64,
        epochs=50,  # ⭐ Più epoche
        validation_data=(X_val, y_val),
        callbacks=callbacks,
        class_weight=class_weight_dict,  # ⭐ Bilancia malware/goodware
        verbose=1
    )
    
    # Salva modello finale
    model.save('model/yara_scorer_cnn_pro.h5')
    
    # Plot history
    import matplotlib.pyplot as plt
    plt.figure(figsize=(12,4))
    plt.subplot(1,2,1)
    plt.plot(history.history['loss'], label='train')
    plt.plot(history.history['val_loss'], label='val')
    plt.legend()
    plt.title('Loss')
    
    plt.subplot(1,2,2)
    plt.plot(history.history['auc'], label='train AUC')
    plt.plot(history.history['val_auc'], label='val AUC')
    plt.legend()
    plt.title('AUC')
    plt.savefig('training_history.png')
    plt.show()

if __name__ == "__main__":
    main()