from flask import Flask, request, jsonify
from flask_cors import CORS
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import pandas as pd
import numpy as np

app = Flask(__name__)
CORS(app)

# -----------------------------
# Load and preprocess dataset
# -----------------------------
df = pd.read_csv("internships.csv")

# Normalize text fields
for col in ["skills", "sector", "location", "title", "organization"]:
    if col in df.columns:
        df[col] = df[col].fillna("").astype(str).str.lower()

# Weighted combination of fields
def combine_fields(row):
    return (
        (row["skills"] + " ") * 3 +   # skills = high weight
        (row["sector"] + " ") * 2 +   # sector = medium weight
        (row["location"] + " ") * 1   # location = low weight
    )

df["combined"] = df.apply(combine_fields, axis=1)

# Pre-fit TF-IDF
vectorizer = TfidfVectorizer(stop_words="english")
internship_vectors = vectorizer.fit_transform(df["combined"])

# -----------------------------
# Recommendation Function
# -----------------------------
def recommend_internships(skills, location, sector, top_n=5):
    query = ((skills + " ") * 3 + (sector + " ") * 2 + (location + " ") * 1).lower()
    query_vector = vectorizer.transform([query])
    similarity = cosine_similarity(query_vector, internship_vectors).flatten()

    # Get top-N results
    top_indices = np.argsort(similarity)[-top_n:][::-1]
    recommendations = df.iloc[top_indices][
        ["title", "organization", "location", "duration", "stipend", "skills", "sector"]
    ].copy()

    # Add similarity score for ranking
    recommendations["score"] = similarity[top_indices]

    return recommendations.to_dict(orient="records")

# -----------------------------
# API Routes
# -----------------------------

@app.route("/recommend", methods=["POST"])
def recommend():
    data = request.json
    skills = data.get("skills", "")
    location = data.get("location", "")
    sector = data.get("sector", "")
    results = recommend_internships(skills, location, sector, top_n=5)
    return jsonify(results)

# In-memory saved internships
saved_internships = []

@app.route("/saved", methods=["GET", "POST", "DELETE"])
def saved():
    global saved_internships

    if request.method == "GET":
        return jsonify(saved_internships)

    elif request.method == "POST":
        internship = request.json
        if internship not in saved_internships:  # avoid duplicates
            saved_internships.append(internship)
        return jsonify({"message": "Internship saved", "saved": internship}), 201

    elif request.method == "DELETE":
        internship_id = request.json.get("id")
        saved_internships = [i for i in saved_internships if i.get("id") != internship_id]
        return jsonify({"message": "Internship removed"})

# -----------------------------
# Run App
# -----------------------------
if __name__ == "__main__":
    app.run(debug=True)
