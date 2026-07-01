import os
import pickle
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt

# ---------------- PATH SETUP ----------------
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_PATH = os.path.join(BASE_DIR, "..", "data", "cleaned_fitbitdata.csv")
MODEL_PATH = os.path.join(BASE_DIR, "..", "data", "knn_calorie_model.pkl")
SCALER_PATH = os.path.join(BASE_DIR, "..", "data", "scaler.pkl")
# ---------------- LOAD FILES ----------------
df = pd.read_csv(DATA_PATH)

with open(MODEL_PATH, "rb") as file:
    model = pickle.load(file)
with open(SCALER_PATH, "rb") as file:
    scaler = pickle.load(file)

# ---------------- PAGE SETUP ----------------
st.set_page_config(page_title="Fitbit Calorie Burn Prediction",layout="wide")

page = st.sidebar.selectbox("Select Page",["Calorie Prediction","Model Insights","Workout Clusters"])

#---------------- PAGE 1 ----------------
if page == "Calorie Prediction":

    st.title("Fitbit Calorie Burn Prediction")
    st.write("Predict calories burned during a workout session using the trained XGBoost model.")

    col1, col2, col3 = st.columns(3)

    with col1:
        age = st.number_input("Age", 18, 60, 30)
        gender = st.selectbox("Gender", ["female", "male"])
        weight = st.number_input("Weight (kg)", 35.0, 130.0, 70.0)
        height = st.number_input("Height (m)", 1.40, 2.00, 1.70)

    with col2:
        max_bpm = st.number_input("Max BPM", 100, 220, 180)
        avg_bpm = st.number_input("Avg BPM", 80, 200, 145)
        resting_bpm = st.number_input("Resting BPM", 40, 100, 70)
        session_duration = st.number_input("Session Duration (hours)", 0.1, 3.0, 1.0)

    with col3:
        fat_percentage = st.number_input("Fat Percentage", 5.0, 50.0, 22.0)
        water_intake = st.number_input("Water Intake (liters)", 1.0, 7.0, 3.5)
        workout_frequency = st.number_input("Workout Frequency (days/week)", 1, 7, 4)
        experience_level = st.selectbox("Experience Level", [0, 1, 2])

    workout_type = st.selectbox("Workout Type",["cardio", "hiit", "mixed", "strength", "yoga"])

    bmi = weight / (height ** 2)

    base_met_map = {"cardio": 7.0,"hiit": 9.5,"mixed": 6.0,"strength": 6.0,"yoga": 3.0}

    base_met = base_met_map[workout_type]
    hr_intensity = avg_bpm / max_bpm
    effective_met = base_met * hr_intensity

    input_data = pd.DataFrame([{
        "age": age,
        "weight(kg)": weight,
        "height(m)": height,
        "max_bpm": max_bpm,
        "avg_bpm": avg_bpm,
        "resting_bpm": resting_bpm,
        "session_duration(hours)": session_duration,
        "fat_percentage": fat_percentage,
        "water_intake(liters)": water_intake,
        "workout_frequency(days/week)": workout_frequency,
        "experience_level": experience_level,
        "bmi": bmi,
        "base_met": base_met,
        "hr_intensity": hr_intensity,
        "effective_met": effective_met,
        "gender_male": 1 if gender == "male" else 0,
        "workout_type_hiit": 1 if workout_type == "hiit" else 0,
        "workout_type_mixed": 1 if workout_type == "mixed" else 0,
        "workout_type_strength": 1 if workout_type == "strength" else 0,
        "workout_type_yoga": 1 if workout_type == "yoga" else 0
    }])

    if st.button("Predict Calories Burned"):
        input_scaled = scaler.transform(input_data)
        prediction = model.predict(input_data)[0]
        st.success(f"Predicted Calories Burned: {prediction:.2f} kcal")

# ---------------- PAGE 2 ----------------
elif page == "Model Insights":

    st.title("Model Insights")

    results = pd.DataFrame({
        "Model": [
            "Linear Regression",
            "Ridge Regression",
            "Lasso Regression",
            "KNN",
            "Decision Tree",
            "Random Forest",
            "SVR",
            "XGBoost"],

        "R2 Score": [
            0.9113,
            0.9113,
            0.9113,
            0.9429,
            0.9939,
            0.9979,
            0.8782,
            0.9990]})

    st.subheader("Regression Model Comparison")
    st.dataframe(results)

    fig, ax = plt.subplots(figsize=(10, 5))
    ax.bar(results["Model"], results["R2 Score"])
    ax.set_title("Model Comparison Based on R² Score")
    ax.set_ylabel("R² Score")
    ax.tick_params(axis="x", rotation=45)
    st.pyplot(fig)

    st.subheader("Best Model")
    st.success("Selected Model: KNN Regressor with R² Score = 0.9429")

    st.info(
        "Although XGBoost achieved the highest R² score, KNN was selected for deployment "
        "because it provides a realistic performance range for the synthetic dataset."
    )

# ---------------- PAGE 3 ----------------
elif page == "Workout Clusters":

    st.title("Workout Pattern Clustering")

    cluster_counts = pd.DataFrame({"Cluster": ["Cluster 0", "Cluster 1", "Cluster 2"],"Users": [4673, 6646, 2783]})

    st.subheader("Cluster Distribution")
    st.dataframe(cluster_counts)

    fig, ax = plt.subplots(figsize=(6, 4))
    ax.bar(cluster_counts["Cluster"], cluster_counts["Users"])
    ax.set_title("Cluster Distribution")
    ax.set_xlabel("Cluster")
    ax.set_ylabel("Number of Users")
    st.pyplot(fig)

    st.subheader("Cluster Interpretation")

    st.markdown("""
    **Cluster 0: High Intensity Fitness Enthusiasts**  
    Users with longer workout duration, higher workout frequency, higher experience level, and higher calorie burn.

    **Cluster 1: Casual / Beginner Fitness Users**  
    Users with moderate calorie burn, shorter workout duration, and lower experience level.

    **Cluster 2: Low Intensity Wellness Users**  
    Users with low MET values and lower calorie expenditure, likely representing light activity or wellness-focused workouts.
    """)

    st.info("Final KMeans clustering used K = 3 with Silhouette Score = 0.1873")