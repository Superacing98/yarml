import pandas as pd
import lightgbm as lgb
from xgboost import XGBClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
import os
import joblib
import sys


INPUT_CSV = 'dataset\\features_dataset_v2.csv'
MODEL_OUTPUT_PATH = 'model'

def scale_features(X_train, X_test):
    from sklearn.preprocessing import StandardScaler
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    joblib.dump(scaler, os.path.join(MODEL_OUTPUT_PATH, 'feature_scaler.joblib'))
    return X_train_scaled, X_test_scaled

def train_model(model, filename, scale_data=False):
    MODEL_OUTPUT_FILE = os.path.join(MODEL_OUTPUT_PATH, filename)    

    if not os.path.exists(INPUT_CSV):
        print(f"Errore: il file di input '{INPUT_CSV}' non esiste. Assicurarsi di aver eseguito prima lo scritp 'feature_engineering.py'.")
    else:
        print(f"Caricamento del dataset da '{INPUT_CSV}'...")
        df = pd.read_csv(INPUT_CSV)

        X = df.drop(columns=['stringa', 'label'], axis=1)
        y = df['label']

        print(f"Dataset caricato con {X.shape[0]} campioni e {X.shape[1]} features ciascuno.")
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
        print(f"Suddivisione del dataset: {X_train.shape[0]} campioni per l'addestramento, {X_test.shape[0]} per il test.")

        if scale_data:
            print("Scalatura delle features...")
            X_train, X_test = scale_features(X_train, X_test)
            print("Scalatura completata.")

        print("\nInizio addestramento del classificatore...")
        model.fit(X_train, y_train)
        print("Addestramento completato.")

        print("\nValutazione del modello sul set di test...")
        y_pred = model.predict(X_test)

        print(f"Accuratezza: {accuracy_score(y_test, y_pred):.4f}")
        print("\nReport di classificazione:")
        print(classification_report(y_test, y_pred, target_names=['Benign(0)', 'Malicious(1)']))

        print("\nMatrice di confusione:")
        print(confusion_matrix(y_test, y_pred))
        print("Righe: Valori veri, Colonne: Predetti")

        print(f"\nSalvataggio del modello addestrato in '{MODEL_OUTPUT_FILE}'...")
        try:
            joblib.dump(model, MODEL_OUTPUT_FILE)
            print(f"Modello salvato con successo in '{MODEL_OUTPUT_FILE}'.")
        except Exception as e:
            print(f"Errore nel salvataggio del modello: {e}")


if __name__ == "__main__":

    model = None

    match sys.argv[1]:
        case "lgbm":
            print("Addestramento del modello LightGBM")
            model = lgb.LGBMClassifier(objective='binary', random_state=42)
            train_model(model, "yara_string_scorer_v2_lgbm.joblib")
        case "xgboost":
            print("Addestramento del modello XGBoost")
            model = XGBClassifier(objective='binary:logistic', use_label_encoder=False, eval_metric='logloss', random_state=42)
            train_model(model, "yara_string_scorer_v2_xgboost.joblib")
        case "rf":
            print("Addestramento del modello Random Forest")
            model = RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1)
            train_model(model, "yara_string_scorer_v2_rf.joblib")
        case "mlpc":
            print("Addestramento del modello Multi-Layer Perceptron Classifier")
            from sklearn.neural_network import MLPClassifier
            model = MLPClassifier(hidden_layer_sizes=(200, ), max_iter=500, random_state=42, early_stopping=True)
            train_model(model, "yara_string_scorer_v2_mlpc.joblib", scale_data=True)
        case _:
            print("Modello non supportato")