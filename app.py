import streamlit as st
import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.cluster import KMeans

st.title("🧠 AI Productivity Analyzer")

# Upload file
uploaded_file = st.file_uploader("Upload your dataset (CSV)", type=["csv"])

if uploaded_file:
    df = pd.read_csv(uploaded_file)

    st.write("### 📊 Dataset Preview")
    st.write(df.head())

    # Preprocessing
    df = df.dropna(subset=['productivity_score'])

    df['is_social_media'] = df['app_used'].apply(
        lambda x: 1 if x in ['YouTube', 'Instagram'] else 0
    )

    df['productive_label'] = df['productivity_score'].apply(
        lambda x: 1 if x >= 0.6 else 0
    )

    X = df[['duration_minutes','distractions','break_time_minutes','mood','is_social_media']]
    X = X.fillna(X.mean())
    y = df['productive_label']

    # Train model
    model = RandomForestClassifier(max_depth=5)
    model.fit(X, y)

    df['prediction'] = model.predict(X)

    # Clustering
    kmeans = KMeans(n_clusters=3)
    df['cluster'] = kmeans.fit_predict(X)

    # Cluster labels
    df['cluster_label'] = df['cluster'].map({
        0: "Low Productivity",
        1: "Moderate Productivity",
        2: "High Productivity"
    })

    # Recommendation function
    def recommend(row):
        if row['distractions'] > 7:
            return "Use focus mode"
        elif row['break_time_minutes'] > 40:
            return "Reduce break time"
        elif row['is_social_media'] == 1:
            return "Avoid social media"
        else:
            return "Good performance"

    df['recommendation'] = df.apply(recommend, axis=1)

    st.write("### 🤖 Predictions & Insights")
    st.write(df[['user_name','prediction','cluster_label','recommendation']])

    st.write("### 📈 Productivity Distribution")
    st.bar_chart(df['productivity_score'])