from crea_dataset import extract_strings_from_file
from feature_engineering import create_features
from sklearn.preprocessing import StandardScaler
import joblib
import os
import pandas as pd
import sys

MODEL_PATH = "model"
THRESHOLD_SCORE = 0.95

def calculate_malicious_score(file_path, model_path=MODEL_PATH):
    scaler = joblib.load(os.path.join(model_path, 'feature_scaler.joblib'))
    dataset = extract_strings_from_file(file_path)
    features_df = create_features(dataset)

    scaled_features = scaler.transform(features_df.drop(columns=['stringa'], axis=1))

    model = joblib.load(os.path.join(model_path, 'yara_string_scorer_v2_mlpc.joblib'))
    prediction_probabilities = model.predict_proba(scaled_features)[:, 1]

    results = pd.DataFrame({'stringa': features_df['stringa'], 'malicious_score': prediction_probabilities})
    filtered_results = results[results['malicious_score'] >= THRESHOLD_SCORE]
    with open('goodware_whitelist.txt', 'r') as f:
        whitelist = f.readlines()
    whitelist = [line.strip() for line in whitelist]
    final_candidates = filtered_results[~filtered_results['stringa'].isin(whitelist)]

    top_strings = final_candidates.sort_values(by='malicious_score', ascending=False).head(10)
    print(top_strings)

if __name__ == "__main__":
    test_file = sys.argv[1]
    calculate_malicious_score(test_file)