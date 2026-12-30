import os
import joblib
import pandas as pd
import streamlit as st
from sklearn.pipeline import Pipeline
from xgboost import XGBClassifier

st.set_page_config(
    page_title="Klasifikasi Engagement Pemain Game Online",
    page_icon="🎮",
    layout="wide"
)


@st.cache_resource
def load_model_artifact(model_path: str = "model_terbaik.joblib"):
    if not os.path.exists(model_path):
        return None
    data = joblib.load(model_path)
    if "pipeline" not in data:
        if data["best_model_name"] == "XGBoost":
            clf = XGBClassifier()
            clf.load_model(bytearray(data["xgb_raw_json"]))
        else:
            clf = data["classifier"]
        data["pipeline"] = Pipeline([
            ("preprocessor", data["preprocessor"]),
            ("classifier", clf)
        ])
    return data


artifact = load_model_artifact("model_terbaik.joblib")

st.title("🎮 Klasifikasi Tingkat Keterlibatan Pemain Game Online")
st.markdown(
    "Aplikasi prediksi **Engagement Level** pemain (*Low*, *Medium*, *High*) "
    "berdasarkan profil demografi dan perilaku bermain menggunakan pendekatan **KDD (Knowledge Discovery in Databases)**."
)

if artifact is None:
    st.error(
        "File `model_terbaik.joblib` tidak ditemukan di direktori aplikasi. "
        "Pastikan file `model_terbaik.joblib` hasil running Kaggle berada satu folder dengan `onlinegamingbehavior.py`."
    )
    st.stop()

pipeline = artifact["pipeline"]
best_model_name = artifact["best_model_name"]
inv_label_mapping = artifact["inv_label_mapping"]
eval_df = pd.DataFrame(artifact["evaluation_table"])
fi_df = pd.DataFrame(artifact["feature_importance"])
cat_options = artifact["categorical_options"]

# Sidebar ringkasan model
with st.sidebar:
    st.header("ℹ️ Informasi Model")
    st.success(f"**Model Terbaik:** {best_model_name}")
    best_row = eval_df.iloc[0]
    st.metric("Accuracy (Test Set)", f"{best_row['Accuracy'] * 100:.2f}%")
    st.metric("F1-Score (Macro)", f"{best_row['F1-Score (Macro)']:.4f}")
    st.caption("Dataset: Online Gaming Behavior Insights (40.034 pemain)")

tab_pred, tab_eval = st.tabs(["🔮 Prediksi Pemain", "📊 Evaluasi & Insight KDD"])

with tab_pred:
    st.subheader("Masukkan Data Profil & Perilaku Pemain")

    with st.form("prediction_form"):
        col1, col2, col3 = st.columns(3)

        with col1:
            age = st.number_input("Usia Pemain (Age)", min_value=10, max_value=80, value=25, step=1)
            gender = st.selectbox("Jenis Kelamin (Gender)", options=cat_options["Gender"])
            location = st.selectbox("Wilayah (Location)", options=cat_options["Location"])
            game_genre = st.selectbox("Genre Game (GameGenre)", options=cat_options["GameGenre"])

        with col2:
            game_difficulty = st.selectbox(
                "Tingkat Kesulitan (GameDifficulty)",
                options=cat_options["GameDifficulty"],
                index=1
            )
            play_time_hours = st.number_input(
                "Total Jam Bermain (PlayTimeHours)",
                min_value=0.0, max_value=100.0, value=12.0, step=0.5
            )
            sessions_per_week = st.number_input(
                "Jumlah Sesi per Minggu (SessionsPerWeek)",
                min_value=0, max_value=50, value=10, step=1
            )
            avg_session_duration = st.number_input(
                "Rata-rata Durasi Sesi / Menit (AvgSessionDurationMinutes)",
                min_value=1, max_value=300, value=95, step=5
            )

        with col3:
            in_game_purchases = st.selectbox(
                "Pembelian Dalam Game (InGamePurchases)",
                options=[0, 1],
                format_func=lambda x: "Ya (1)" if x == 1 else "Tidak (0)"
            )
            player_level = st.number_input(
                "Level Pemain (PlayerLevel)",
                min_value=1, max_value=100, value=50, step=1
            )
            achievements_unlocked = st.number_input(
                "Achievement Terbuka (AchievementsUnlocked)",
                min_value=0, max_value=100, value=25, step=1
            )

        submitted = st.form_submit_button("Prediksi Engagement Level", use_container_width=True)

    if submitted:
        input_df = pd.DataFrame([{
            "Age": age,
            "Gender": gender,
            "Location": location,
            "GameGenre": game_genre,
            "PlayTimeHours": float(play_time_hours),
            "InGamePurchases": int(in_game_purchases),
            "GameDifficulty": game_difficulty,
            "SessionsPerWeek": int(sessions_per_week),
            "AvgSessionDurationMinutes": int(avg_session_duration),
            "PlayerLevel": int(player_level),
            "AchievementsUnlocked": int(achievements_unlocked),
        }])

        pred_idx = int(pipeline.predict(input_df)[0])
        pred_label = inv_label_mapping[pred_idx]
        proba = pipeline.predict_proba(input_df)[0]

        st.divider()
        res_col1, res_col2 = st.columns([1.2, 1])

        with res_col1:
            st.subheader("Hasil Klasifikasi")
            if pred_label == "High":
                st.success(f"### Engagement Level: **{pred_label}** 🔥")
                st.write(
                    "Pemain menunjukkan intensitas dan konsistensi bermain yang sangat tinggi. "
                    "Cocok diberikan *reward* loyalitas, *event* kompetitif, atau penawaran *battle pass*."
                )
            elif pred_label == "Medium":
                st.info(f"### Engagement Level: **{pred_label}** ⚡")
                st.write(
                    "Pemain aktif secara reguler dengan tingkat keterlibatan menengah. "
                    "Berpotensi ditingkatkan ke *High* melalui misi harian atau bonus progres."
                )
            else:
                st.warning(f"### Engagement Level: **{pred_label}** 💤")
                st.write(
                    "Pemain memiliki frekuensi atau durasi bermain yang rendah dan berisiko *churn*. "
                    "Disarankan memberikan notifikasi *comeback* atau hadiah login ringan."
                )

        with res_col2:
            st.subheader("Probabilitas Tiap Kelas")
            prob_df = pd.DataFrame({
                "Engagement Level": [inv_label_mapping[i] for i in range(len(proba))],
                "Probabilitas (%)": [round(float(p) * 100, 2) for p in proba]
            }).set_index("Engagement Level")
            st.bar_chart(prob_df)
            st.dataframe(prob_df, use_container_width=True)

with tab_eval:
    st.subheader("Perbandingan Performa 3 Algoritma Klasifikasi (Hasil Running Kaggle)")
    st.dataframe(eval_df, use_container_width=True, hide_index=True)

    st.subheader(f"Top 10 Fitur Paling Berpengaruh ({best_model_name})")
    fi_chart_df = fi_df.set_index("Fitur")[["Importance"]]
    st.bar_chart(fi_chart_df)
    st.dataframe(fi_df, use_container_width=True, hide_index=True)