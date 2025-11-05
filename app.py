# app.py
from flask import Flask, render_template, request, jsonify
import pickle
import pandas as pd
import numpy as np

app = Flask(__name__)

# Load data and models
df = pd.DataFrame(pickle.load(open("medicine_dict_kmeans.pkl", "rb")))
kmeans = pickle.load(open("kmeans_model.pkl", "rb"))
vectorizer_kmeans = pickle.load(open("vectorizer_kmeans.pkl", "rb"))

# Define severity levels and their corresponding dosages
SEVERITY_LEVELS = ['Low', 'Moderate', 'High']
DOSAGE_MAPPING = {
    'Low': {
        'tablet': '125mg tablet',
        'syrup': '2.5ml (62.5mg)',
    },
    'Moderate': {
        'tablet': '250mg tablet',
        'syrup': '5ml (125mg)',
    },
    'High': {
        'tablet': '500mg tablet',
        'syrup': '10ml (250mg)',
    }
}

@app.route("/", methods=["GET", "POST"])
def index():
    selected = None
    recommendations = []
    extra_info = {}

    if request.method == "POST":
        selected = request.form["medicine"]
        idx = df[df["Drug_Name"] == selected].index[0]

        # Get current cluster and reason
        cluster_id = df.loc[idx, 'cluster']
        selected_reason = df.loc[idx, 'Reason']
        if isinstance(selected_reason, list):
            selected_reason = selected_reason[0]  # Use the first reason if multi-label

        # Filter by cluster
        cluster_group = df[df['cluster'] == cluster_id]
        cluster_group = cluster_group[cluster_group.index != idx]

        # Now filter that group by matching reason
        filtered_group = cluster_group[
            cluster_group['Reason'].apply(lambda r: selected_reason in r if isinstance(r, list) else selected_reason == r)
        ]

        # If not enough from filtered group, fall back to reason-based
        if len(filtered_group) < 5:
            fallback_group = df[
                df['Reason'].apply(lambda r: selected_reason in r if isinstance(r, list) else selected_reason == r)
            ]
            fallback_group = fallback_group[fallback_group.index != idx]
            combined_group = pd.concat([filtered_group, fallback_group]).drop_duplicates().head(5)
        else:
            combined_group = filtered_group.head(5)

        # Build recommendation list
        for _, med in combined_group.iterrows():
            recommendations.append({
                "name": med['Drug_Name'],
                "rating": float(med.get('Rating', 0))
            })

        # Extra medicine info
        extra_info = {
            "predicted": ", ".join(df.loc[idx, 'Reason']) if isinstance(df.loc[idx, 'Reason'], list) else df.loc[idx, 'Reason'],
            "description": " ".join(df.loc[idx, 'Description']) if isinstance(df.loc[idx, 'Description'], list) else df.loc[idx, 'Description'],
            "timing": df.loc[idx].get("When to Take", "N/A"),
            "rating": float(df.loc[idx].get("Rating", 0)),
            "diet": df.loc[idx].get("Diet", "N/A"),
            "precautions": df.loc[idx].get("Precautions", "N/A"),
            "workout": df.loc[idx].get("Workout", "N/A"),
        }

    return render_template("index.html",
                           medicines=df['Drug_Name'].values,
                           selected=selected,
                           recommendations=recommendations,
                           extra_info=extra_info)

@app.route("/dosage-calculator", methods=["GET", "POST"])
def calculate_dosage():
    medicines = df['Drug_Name'].values
    dosage_info = None

    if request.method == "POST":
        medicine = request.form.get("medicine")
        age = float(request.form.get("age"))
        weight = float(request.form.get("weight"))
        severity = request.form.get("severity")

        # Get medicine information
        med_info = df[df["Drug_Name"] == medicine].iloc[0]
        
        # Determine medication type and dosage based on age and severity
        medication_type = 'syrup' if age <= 14 else 'tablet'
        base_dosage = DOSAGE_MAPPING[severity][medication_type]
        
        # Calculate frequency based on severity
        if severity == 'Low':
            frequency = "Every 8 hours (3 times a day)"
        elif severity == 'Moderate':
            frequency = "Every 6 hours (4 times a day)"
        else:  # High
            frequency = "Every 4-6 hours as needed"

        # Determine duration based on severity
        if severity == 'Low':
            duration = "3-5 days"
        elif severity == 'Moderate':
            duration = "5-7 days"
        else:  # High
            duration = "7-10 days or as directed by healthcare provider"

        # Generate special instructions
        instructions = []
        if age <= 14:
            instructions.append(f"Use provided measuring cup/spoon for accurate {medication_type} dosing")
            if weight < 10:
                instructions.append("Consult pediatrician for exact dosing")
        else:
            if severity == 'High':
                instructions.append("Take with food to minimize stomach upset")
                instructions.append("Seek medical attention if symptoms persist")

        if weight < 50:
            instructions.append("Dose may need adjustment based on weight")

        # Add general instructions
        instructions.append("Stay hydrated")
        instructions.append("Complete the full course as recommended")
        
        dosage_info = {
            "medicine": medicine,
            "dosage": base_dosage,
            "frequency": frequency,
            "duration": duration,
            "instructions": " • ".join(instructions)
        }

    return render_template("dosage.html", 
                         medicines=medicines, 
                         severity_levels=SEVERITY_LEVELS,
                         dosage_info=dosage_info)

if __name__ == "__main__":
    app.run(debug=True)
