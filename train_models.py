import pandas as pd
import numpy as np
import joblib
import os
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor, GradientBoostingRegressor
from sklearn.cluster import KMeans
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, r2_score, classification_report

FEATURE_COLS = [
    'study_hours_per_day', 'sleep_hours_per_day', 'prev_sem_gpa',
    'sample_papers_solved', 'extra_curricular_hrs_per_week', 'attendance_percent'
]
SUBJECT_COLS = ['maths_score', 'science_score', 'english_score', 'programming_score', 'dbms_score']

def train_all_models(df, model_dir='models'):
    os.makedirs(model_dir, exist_ok=True)
    results = {}

    X = df[FEATURE_COLS]
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    joblib.dump(scaler, f'{model_dir}/scaler.pkl')

    # 1. Score prediction (regression)
    y_score = df['avg_score']
    Xtr, Xte, ytr, yte = train_test_split(X_scaled, y_score, test_size=0.2, random_state=42)
    reg = GradientBoostingRegressor(n_estimators=150, max_depth=4, random_state=42)
    reg.fit(Xtr, ytr)
    r2 = r2_score(yte, reg.predict(Xte))
    joblib.dump(reg, f'{model_dir}/score_predictor.pkl')
    results['score_predictor_r2'] = round(r2, 4)

    # 2. Performance classification
    le = LabelEncoder()
    y_perf = le.fit_transform(df['performance_label'])
    Xtr, Xte, ytr, yte = train_test_split(X_scaled, y_perf, test_size=0.2, random_state=42)
    clf = RandomForestClassifier(n_estimators=150, random_state=42)
    clf.fit(Xtr, ytr)
    acc = accuracy_score(yte, clf.predict(Xte))
    joblib.dump(clf, f'{model_dir}/performance_classifier.pkl')
    joblib.dump(le, f'{model_dir}/label_encoder.pkl')
    results['classifier_accuracy'] = round(acc, 4)

    # 3. At-risk detection
    y_risk = df['at_risk']
    Xtr, Xte, ytr, yte = train_test_split(X_scaled, y_risk, test_size=0.2, random_state=42)
    risk_clf = RandomForestClassifier(n_estimators=100, class_weight='balanced', random_state=42)
    risk_clf.fit(Xtr, ytr)
    risk_acc = accuracy_score(yte, risk_clf.predict(Xte))
    joblib.dump(risk_clf, f'{model_dir}/risk_detector.pkl')
    results['risk_detector_accuracy'] = round(risk_acc, 4)

    # 4. KMeans Clustering (4 groups)
    kmeans = KMeans(n_clusters=4, random_state=42, n_init=10)
    cluster_labels = kmeans.fit_predict(X_scaled)
    df = df.copy()
    df['cluster'] = cluster_labels
    joblib.dump(kmeans, f'{model_dir}/kmeans.pkl')

    # Name clusters by avg score
    cluster_avg = df.groupby('cluster')['avg_score'].mean().sort_values()
    cluster_names = {int(k): v for k, v in zip(cluster_avg.index, ['Struggling', 'Below Average', 'Good', 'High Achiever'])}
    joblib.dump(cluster_names, f'{model_dir}/cluster_names.pkl')
    results['cluster_names'] = cluster_names

    # 5. Feature importance
    importances = dict(zip(FEATURE_COLS, reg.feature_importances_))
    joblib.dump(importances, f'{model_dir}/feature_importances.pkl')
    results['feature_importances'] = importances

    df.to_csv('data/students_with_clusters.csv', index=False)
    print("✅ All models trained and saved.")
    for k, v in results.items():
        print(f"   {k}: {v}")
    return results


if __name__ == '__main__':
    from generate_data import generate_sample_data
    df = generate_sample_data(300)
    df.to_csv('data/students.csv', index=False)
    train_all_models(df)
