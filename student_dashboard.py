import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import matplotlib.pyplot as plt
import time
from matplotlib import cm
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, mean_squared_error

# ----------------- CSS Styling -----------------
st.markdown("""
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Poppins:wght@400;600&display=swap');
    html, body, [class*="css"] {
        font-family: 'Poppins', sans-serif;
    }
    h1 {
        background: linear-gradient(to right, #4facfe, #00f2fe);
        color: white;
        padding: 12px;
        border-radius: 10px;
        text-align: center;
    }
    div.stButton > button {
        background-color: #4facfe;
        color: white;
        border-radius: 8px;
        padding: 8px 16px;
        border: none;
        font-weight: 600;
        transition: 0.3s;
    }
    div.stButton > button:hover {
        background-color: #00c6ff;
        transform: scale(1.02);
    }
    table {
        border-collapse: collapse;
        width: 100%;
        border-radius: 10px;
        overflow: hidden;
    }
    th {
        background-color: #4facfe;
        color: white;
        padding: 8px;
        text-align: center;
    }
    td {
        padding: 8px;
        text-align: center;
    }
    tr:nth-child(even) {
        background-color: #f2f8ff;
    }
    tr:hover {
        background-color: #d6eaff;
    }
    </style>
""", unsafe_allow_html=True)

# ----------------- App Title -----------------
st.title("📊 Student Performance Dashboard")

# ----------------- File Upload -----------------
uploaded_file = st.file_uploader("Upload your CSV file", type=["csv"])

if uploaded_file is not None:
    df = pd.read_csv(uploaded_file)

    # ----------------- Summary -----------------
    st.subheader("📋 Dataset Summary")
    st.write(df.describe())

    # ----------------- Subject Selection -----------------
    subjects = st.multiselect("Select subjects for analysis", df.columns[1:], default=df.columns[1:4])

    if len(subjects) >= 2:
        df["Average"] = df[subjects].mean(axis=1)
        st.success("📊 Average scores calculated!")

        # ----------------- Top Performer -----------------
        top_student = df.loc[df["Average"].idxmax()]
        st.success(f"🏆 Top Student: {top_student['Name']} ({top_student['Average']:.2f} average)")

        # ----------------- View Switch -----------------
        view_option = st.radio("📌 Choose View:", ["📋 Table View", "📈 Graph View"])

        if view_option == "📋 Table View":
            st.dataframe(df.style.set_table_styles(
                [{'selector': 'th', 'props': [('background-color', '#4facfe'), ('color', 'white')]}]
            ))

        elif view_option == "📈 Graph View":
            st.subheader("Average Score Chart (Animated)")
            fig, ax = plt.subplots(figsize=(8, 4))
            colors = cm.PuBu(np.linspace(0.3, 0.9, len(df)))
            bars = ax.bar(df["Name"], [0]*len(df), color=colors, edgecolor='black', linewidth=0.7)

            ax.set_ylabel("Average Score", fontsize=12, fontweight='bold')
            ax.set_xlabel("Student Name", fontsize=12, fontweight='bold')
            ax.set_title("Average Scores per Student", fontsize=14, fontweight='bold', color="#6a11cb")
            plt.xticks(rotation=45, ha='right', fontsize=10)
            ax.spines['top'].set_visible(False)
            ax.spines['right'].set_visible(False)

            placeholder = st.empty()

            for frame in np.linspace(0, 1, 30):
                for bar, height in zip(bars, df["Average"]):
                    bar.set_height(height * frame)
                placeholder.pyplot(fig)
                time.sleep(0.05)

            for bar in bars:
                height = bar.get_height()
                ax.annotate(f'{height:.1f}', xy=(bar.get_x() + bar.get_width() / 2, height),
                            xytext=(0, 3), textcoords="offset points", ha='center',
                            fontsize=9, color='black')

            placeholder.pyplot(fig)

        # ----------------- Prediction -----------------
        st.subheader("🤖 Predict Scores")

        if len(df) >= 5:  # Ensure enough data
            subjects_selected = st.multiselect("Select subjects for prediction", df.columns[1:], default=df.columns[1:4])

            if len(subjects_selected) >= 2:
                df["Average"] = df[subjects_selected].mean(axis=1)

                X = df[subjects_selected]
                y = df["Average"]

                # Train/test split
                X_train, X_test, y_train, y_test = train_test_split(
                    X, y, test_size=0.2, random_state=42
                )

                model = LinearRegression()
                model.fit(X_train, y_train)

                # Test set predictions
                y_pred = model.predict(X_test)

                # Show MAE & RMSE
                mae = mean_absolute_error(y_test, y_pred)
                rmse = np.sqrt(mean_squared_error(y_test, y_pred))
                st.write(f"MAE: {mae:.2f}")
                st.write(f"RMSE: {rmse:.2f}")

                # Show comparison table
                comparison = pd.DataFrame({
                    "Actual Average": y_test.values,
                    "Predicted Average": y_pred
                }).reset_index(drop=True)
                st.subheader("📝 Test Set Predictions")
                st.dataframe(comparison)

                # Input for new prediction
                st.subheader("🔮 Enter Marks to Predict Average")
                input_data = [st.number_input(f"Enter marks for {subj}", 0, 100, 50) for subj in subjects_selected]

                if st.button("Predict"):
                    if len(input_data) == len(subjects_selected):
                        # Progress bar animation
                        progress = st.progress(0)
                        for i in range(101):
                            time.sleep(0.01)
                            progress.progress(i)

                        # Make prediction
                        pred = model.predict([input_data])[0]
                        st.success(f"Predicted Average: {pred:.2f}")
                    else:
                        st.error("Please enter marks for all selected subjects.")
            else:
                st.warning("Please select at least 2 subjects for prediction.")
        else:
            st.warning("Not enough data for meaningful prediction (need at least 5 students).")
    else:
        st.warning("Please select at least 2 subjects for analysis.")
else:
    st.info("Please upload a CSV file to start.")
