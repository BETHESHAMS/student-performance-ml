import pandas as pd
import numpy as np

np.random.seed(42)

def generate_sample_data(n=200):
    study_hours = np.random.normal(4.5, 1.5, n).clip(1, 10)
    sleep_hours = np.random.normal(7, 1, n).clip(4, 10)
    prev_sem_gpa = np.random.normal(6.5, 1.5, n).clip(3, 10)
    sample_papers = np.random.randint(0, 20, n).astype(float)
    extra_curricular_hrs = np.random.normal(5, 3, n).clip(0, 20)
    attendance = np.random.normal(80, 10, n).clip(50, 100)

    subjects = ['maths', 'science', 'english', 'programming', 'dbms']
    subject_scores = {}
    for sub in subjects:
        base = (
            study_hours * 5 +
            prev_sem_gpa * 4 +
            sample_papers * 1.5 +
            sleep_hours * 2 +
            attendance * 0.3 +
            np.random.normal(0, 8, n)
        )
        subject_scores[sub] = base.clip(30, 100).round(1)

    avg_score = np.mean([subject_scores[s] for s in subjects], axis=0)

    # final performance label
    performance = pd.cut(
        avg_score,
        bins=[0, 50, 60, 75, 90, 101],
        labels=['Poor', 'Average', 'Good', 'Very Good', 'Excellent']
    )

    at_risk = (avg_score < 55) | (attendance < 65) | (study_hours < 2)

    df = pd.DataFrame({
        'student_id': [f'STU{str(i+1).zfill(4)}' for i in range(n)],
        'name': [f'Student {i+1}' for i in range(n)],
        'study_hours_per_day': study_hours.round(1),
        'sleep_hours_per_day': sleep_hours.round(1),
        'prev_sem_gpa': prev_sem_gpa.round(2),
        'sample_papers_solved': sample_papers.astype(int),
        'extra_curricular_hrs_per_week': extra_curricular_hrs.round(1),
        'attendance_percent': attendance.round(1),
        **{f'{sub}_score': subject_scores[sub] for sub in subjects},
        'avg_score': avg_score.round(2),
        'performance_label': performance,
        'at_risk': at_risk.astype(int)
    })

    return df


if __name__ == '__main__':
    df = generate_sample_data(200)
    df.to_csv('data/students.csv', index=False)
    print(f"Generated {len(df)} student records")
    print(df.head())
