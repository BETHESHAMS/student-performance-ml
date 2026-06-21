from flask import Flask, render_template, request, jsonify, redirect, url_for, flash
import pandas as pd
import numpy as np
import joblib
import os
import json
import plotly
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots

app = Flask(__name__)
app.secret_key = 'student_performance_2024'

MODEL_DIR = 'models'
DATA_FILE = 'data/students_with_clusters.csv'
RAW_DATA_FILE = 'data/students.csv'

FEATURE_COLS = [
    'study_hours_per_day', 'sleep_hours_per_day', 'prev_sem_gpa',
    'sample_papers_solved', 'extra_curricular_hrs_per_week', 'attendance_percent'
]
SUBJECT_COLS = ['maths_score', 'science_score', 'english_score', 'programming_score', 'dbms_score']
SUBJECT_LABELS = ['Maths', 'Science', 'English', 'Programming', 'DBMS']

def load_models():
    models = {}
    files = {
        'scaler': 'scaler.pkl',
        'score_predictor': 'score_predictor.pkl',
        'performance_classifier': 'performance_classifier.pkl',
        'risk_detector': 'risk_detector.pkl',
        'kmeans': 'kmeans.pkl',
        'label_encoder': 'label_encoder.pkl',
        'cluster_names': 'cluster_names.pkl',
        'feature_importances': 'feature_importances.pkl'
    }
    for key, fname in files.items():
        path = os.path.join(MODEL_DIR, fname)
        if os.path.exists(path):
            models[key] = joblib.load(path)
    return models

def load_data():
    f = DATA_FILE if os.path.exists(DATA_FILE) else RAW_DATA_FILE
    if os.path.exists(f):
        return pd.read_csv(f)
    return pd.DataFrame()

def predict_student(features_dict, models):
    X = np.array([[features_dict[c] for c in FEATURE_COLS]])
    X_scaled = models['scaler'].transform(X)

    predicted_score = float(models['score_predictor'].predict(X_scaled)[0])
    perf_encoded = models['performance_classifier'].predict(X_scaled)[0]
    perf_label = models['label_encoder'].inverse_transform([perf_encoded])[0]
    risk = int(models['risk_detector'].predict(X_scaled)[0])
    risk_proba = float(models['risk_detector'].predict_proba(X_scaled)[0][1])
    cluster_id = int(models['kmeans'].predict(X_scaled)[0])
    cluster_name = models['cluster_names'].get(cluster_id, 'Unknown')

    return {
        'predicted_score': round(predicted_score, 1),
        'performance_label': perf_label,
        'at_risk': risk,
        'risk_probability': round(risk_proba * 100, 1),
        'cluster': cluster_name,
        'recommendations': generate_recommendations(features_dict, predicted_score, risk)
    }

def generate_recommendations(f, score, risk):
    recs = []
    if f['study_hours_per_day'] < 4:
        recs.append({'icon': '📚', 'text': 'Increase study hours to at least 4–5 hours/day for better retention.'})
    if f['sleep_hours_per_day'] < 6.5:
        recs.append({'icon': '😴', 'text': 'Aim for 7–8 hours of sleep to improve memory consolidation and focus.'})
    if f['sample_papers_solved'] < 8:
        recs.append({'icon': '📝', 'text': 'Solve more sample/previous year papers — target at least 10–15 before exams.'})
    if f['attendance_percent'] < 75:
        recs.append({'icon': '🏫', 'text': 'Attendance below 75% affects eligibility and reduces in-class learning.'})
    if f['prev_sem_gpa'] < 6.0:
        recs.append({'icon': '📈', 'text': 'Review weak subjects from the previous semester with a structured revision plan.'})
    if f['extra_curricular_hrs_per_week'] > 12:
        recs.append({'icon': '⚖️', 'text': 'Reduce extra-curricular time — balance is key; cap at 8–10 hrs/week.'})
    if score >= 80:
        recs.append({'icon': '🌟', 'text': 'Great performance! Consider competitive exams, internships, or research projects.'})
    if risk:
        recs.append({'icon': '🚨', 'text': 'You are flagged as at-risk. Connect with your academic advisor immediately.'})
    if not recs:
        recs.append({'icon': '✅', 'text': 'You are on a good track! Keep maintaining your current study habits.'})
    return recs


# ─── Routes ───────────────────────────────────────────────────────────────────

@app.route('/')
def index():
    df = load_data()
    stats = {}
    if not df.empty:
        stats = {
            'total': len(df),
            'avg_score': round(df['avg_score'].mean(), 1),
            'at_risk': int(df['at_risk'].sum()) if 'at_risk' in df.columns else 0,
            'top_performers': int((df['avg_score'] >= 80).sum())
        }
    return render_template('index.html', stats=stats)


@app.route('/predict', methods=['GET', 'POST'])
def predict():
    models = load_models()
    result = None
    form_data = {}
    if request.method == 'POST':
        try:
            form_data = {
                'study_hours_per_day': float(request.form['study_hours']),
                'sleep_hours_per_day': float(request.form['sleep_hours']),
                'prev_sem_gpa': float(request.form['prev_gpa']),
                'sample_papers_solved': float(request.form['sample_papers']),
                'extra_curricular_hrs_per_week': float(request.form['extra_hrs']),
                'attendance_percent': float(request.form['attendance'])
            }
            result = predict_student(form_data, models)
            result['name'] = request.form.get('name', 'Student')
        except Exception as e:
            flash(f'Error: {str(e)}', 'danger')
    return render_template('predict.html', result=result, form_data=form_data)


@app.route('/dashboard')
def dashboard():
    df = load_data()
    if df.empty:
        return render_template('dashboard.html', charts={}, empty=True)

    charts = {}

    # 1. Score distribution
    fig1 = px.histogram(df, x='avg_score', nbins=20, color_discrete_sequence=['#7F77DD'],
                        labels={'avg_score': 'Average Score'}, title='Score Distribution')
    fig1.update_layout(showlegend=False, margin=dict(t=40, b=20, l=20, r=20))
    charts['score_dist'] = json.dumps(fig1, cls=plotly.utils.PlotlyJSONEncoder)

    # 2. Subject averages
    subj_avgs = [df[c].mean() for c in SUBJECT_COLS]
    fig2 = go.Figure(go.Bar(x=SUBJECT_LABELS, y=[round(v, 1) for v in subj_avgs],
                            marker_color=['#7F77DD','#1D9E75','#378ADD','#EF9F27','#D85A30']))
    fig2.update_layout(title='Average Score by Subject', margin=dict(t=40, b=20, l=20, r=20))
    charts['subject_avg'] = json.dumps(fig2, cls=plotly.utils.PlotlyJSONEncoder)

    # 3. Study hours vs avg score
    fig3 = px.scatter(df, x='study_hours_per_day', y='avg_score',
                      color='performance_label', size='sample_papers_solved',
                      hover_data=['attendance_percent'],
                      title='Study Hours vs Avg Score',
                      color_discrete_sequence=px.colors.qualitative.Set2)
    fig3.update_layout(margin=dict(t=40, b=20, l=20, r=20))
    charts['study_vs_score'] = json.dumps(fig3, cls=plotly.utils.PlotlyJSONEncoder)

    # 4. Cluster scatter
    if 'cluster' in df.columns:
        cn = load_models().get('cluster_names', {})
        df['cluster_name'] = df['cluster'].map(cn)
        fig4 = px.scatter(df, x='study_hours_per_day', y='avg_score',
                          color='cluster_name', title='Student Clusters',
                          color_discrete_sequence=['#D85A30','#EF9F27','#1D9E75','#7F77DD'])
        fig4.update_layout(margin=dict(t=40, b=20, l=20, r=20))
        charts['clusters'] = json.dumps(fig4, cls=plotly.utils.PlotlyJSONEncoder)

    # 5. Feature importance
    models = load_models()
    if 'feature_importances' in models:
        fi = models['feature_importances']
        labels = [k.replace('_', ' ').title() for k in fi.keys()]
        values = list(fi.values())
        sorted_pairs = sorted(zip(values, labels), reverse=True)
        sv, sl = zip(*sorted_pairs)
        fig5 = go.Figure(go.Bar(x=list(sv), y=list(sl), orientation='h',
                                marker_color='#7F77DD'))
        fig5.update_layout(title='Feature Importance for Score Prediction',
                           margin=dict(t=40, b=20, l=20, r=20))
        charts['feature_imp'] = json.dumps(fig5, cls=plotly.utils.PlotlyJSONEncoder)

    # 6. At-risk pie
    risk_counts = df['at_risk'].value_counts()
    fig6 = go.Figure(go.Pie(labels=['Safe', 'At Risk'],
                            values=[risk_counts.get(0, 0), risk_counts.get(1, 0)],
                            marker_colors=['#1D9E75', '#D85A30'], hole=0.4))
    fig6.update_layout(title='At-Risk vs Safe Students', margin=dict(t=40, b=20, l=20, r=20))
    charts['risk_pie'] = json.dumps(fig6, cls=plotly.utils.PlotlyJSONEncoder)

    # 7. Sleep vs score
    fig7 = px.scatter(df, x='sleep_hours_per_day', y='avg_score',
                      color='at_risk', title='Sleep Hours vs Score',
                      color_discrete_map={0: '#1D9E75', 1: '#D85A30'})
    fig7.update_layout(margin=dict(t=40, b=20, l=20, r=20))
    charts['sleep_vs_score'] = json.dumps(fig7, cls=plotly.utils.PlotlyJSONEncoder)

    # 8. Performance label distribution
    if 'performance_label' in df.columns:
        perf_counts = df['performance_label'].value_counts().reset_index()
        perf_counts.columns = ['label', 'count']
        fig8 = px.bar(perf_counts, x='label', y='count', color='label',
                      title='Performance Label Distribution',
                      color_discrete_sequence=['#D85A30','#EF9F27','#378ADD','#1D9E75','#7F77DD'])
        fig8.update_layout(showlegend=False, margin=dict(t=40, b=20, l=20, r=20))
        charts['perf_dist'] = json.dumps(fig8, cls=plotly.utils.PlotlyJSONEncoder)

    summary = {
        'total': len(df),
        'avg_score': round(df['avg_score'].mean(), 1),
        'at_risk': int(df['at_risk'].sum()),
        'top': int((df['avg_score'] >= 80).sum()),
        'avg_study': round(df['study_hours_per_day'].mean(), 1),
        'avg_sleep': round(df['sleep_hours_per_day'].mean(), 1),
    }

    return render_template('dashboard.html', charts=charts, summary=summary, empty=False)


@app.route('/students')
def students():
    df = load_data()
    if df.empty:
        return render_template('students.html', students=[], empty=True)
    models = load_models()
    cn = models.get('cluster_names', {})
    if 'cluster' in df.columns:
        df['cluster_name'] = df['cluster'].map(cn)
    records = df.to_dict('records')
    return render_template('students.html', students=records, empty=False)


@app.route('/api/retrain', methods=['POST'])
def retrain():
    try:
        import sys
        sys.path.insert(0, 'utils')
        from generate_data import generate_sample_data
        from train_models import train_all_models
        df = generate_sample_data(300)
        os.makedirs('data', exist_ok=True)
        df.to_csv(RAW_DATA_FILE, index=False)
        results = train_all_models(df)
        return jsonify({'status': 'ok', 'results': str(results)})
    except Exception as e:
        return jsonify({'status': 'error', 'message': str(e)}), 500


if __name__ == '__main__':
    # Auto-train on first run if models not present
    if not os.path.exists('models/scaler.pkl'):
        print("Training models for first time...")
        import sys
        sys.path.insert(0, 'utils')
        from utils.generate_data import generate_sample_data
        from utils.train_models import train_all_models
        os.makedirs('data', exist_ok=True)
        df = generate_sample_data(300)
        df.to_csv(RAW_DATA_FILE, index=False)
        train_all_models(df)
    app.run(debug=True, port=5000)
