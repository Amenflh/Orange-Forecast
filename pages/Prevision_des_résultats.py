import streamlit as st
import pandas as pd
import numpy as np
import joblib
import os
import pickle
from datetime import datetime, timedelta
from tensorflow.keras.models import load_model
from tensorflow.keras.initializers import Orthogonal
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import matplotlib.pyplot as plt
import seaborn as sns
import requests
import plotly.express as px


# CONFIG
st.set_page_config(layout="wide", page_title="Prévision Revenu Orange Tunisie")
st.title("📈 Dashboard Prévisionnel – Orange 🇹🇳")

# SIDEBAR
nb_jours_pred = st.sidebar.slider("🗓 Nombre de jours à prédire", min_value=1, max_value=14, value=7)

# PARAMÈTRES
DATA_PATH = "data/Data amen allah.xlsx"
MODEL_PATH = "model/revenu_model.keras"
FEATURES_USED_PATH = "model/features_used.pkl"
FERIES_FILE = "feries_calendarific.pkl"
SEQ_LEN = 30
API_KEY = "55tUxc67uh65PXrlaaKFT7nfVpZAzSEv"

# MODEL & DATA
@st.cache_resource
def load_lstm_model():
    return load_model(MODEL_PATH, custom_objects={"Orthogonal": Orthogonal()})

@st.cache_data
def load_data():
    df = pd.read_excel(DATA_PATH)
    df['date_achat'] = pd.to_datetime(df['date_achat'])
    df = df.sort_values('date_achat')
    return df

@st.cache_data
def get_holidays_from_api(year):
    url = "https://calendarific.com/api/v2/holidays"
    params = {
        "api_key": API_KEY,
        "country": "TN",
        "year": year,
        "type": "national"
    }
    try:
        response = requests.get(url, params=params, timeout=10)
        response.raise_for_status()
        data = response.json()
        holidays = []
        for h in data['response']['holidays']:
            date_obj = datetime.strptime(h['date']['iso'], "%Y-%m-%d").date()
            name = h['name']
            is_mobile = any(x in name.lower() for x in ['eid', 'fitr', 'adha', 'ramadan', 'mawlid', 'islamic', 'prophet'])
            holidays.append({"date": date_obj, "name": name, "is_mobile": int(is_mobile)})
        return holidays
    except Exception as e:
        st.warning(f"Erreur API jours fériés {year} : {e}")
        return []

def load_holidays(df):
    if os.path.exists(FERIES_FILE):
        with open(FERIES_FILE, "rb") as f:
            feries_data = pickle.load(f)
    else:
        feries_data = {}

    current_years = set(df['date_achat'].dt.year.unique())
    extended_years = sorted(current_years.union({2026, 2027}))

    for year in extended_years:
        if year not in feries_data:
            feries_data[year] = get_holidays_from_api(year)

    with open(FERIES_FILE, "wb") as f:
        pickle.dump(feries_data, f)
    return feries_data

# CHARGEMENT
df = load_data()
if df.empty:
    st.error("Le fichier de données est vide ou non valide.")
    st.stop()

feries_data = load_holidays(df)
model = load_lstm_model()

if not os.path.exists(FEATURES_USED_PATH):
    st.error("Fichier 'features_used.pkl' manquant.")
    st.stop()
features_used = joblib.load(FEATURES_USED_PATH)

# ENRICHISSEMENT DES FEATURES
all_dates = [entry["date"] for y in feries_data for entry in feries_data[y]]
mobile_dates = [entry["date"] for y in feries_data for entry in feries_data[y] if entry["is_mobile"] == 1]

df['jour_ferie'] = df['date_achat'].dt.date.isin(all_dates).astype(int)
df['is_mobile_holiday'] = df['date_achat'].dt.date.isin(mobile_dates).astype(int)
df['day'] = df['date_achat'].dt.day
df['month'] = df['date_achat'].dt.month
df['year'] = df['date_achat'].dt.year
df['dayofweek'] = df['date_achat'].dt.dayofweek
df['week'] = df['date_achat'].dt.isocalendar().week
df['is_weekend'] = df['dayofweek'].isin([5, 6]).astype(int)
df['revenu_jour_-1'] = df['revenu'].shift(1)
df['revenu_jour_-7'] = df['revenu'].shift(7)
df['rolling_mean_7'] = df['revenu'].rolling(7).mean()
df['rolling_std_7'] = df['revenu'].rolling(7).std()
df['revenu_diff'] = df['revenu'].diff()
df['revenu_pct'] = df['revenu'].pct_change()

# RAMADAN (Dictionnaire statique avec fallback)
ramadan_dict = {
    2020: ("2020-04-24", "2020-05-23"),
    2021: ("2021-04-13", "2021-05-12"),
    2022: ("2022-04-02", "2022-05-01"),
    2023: ("2023-03-23", "2023-04-20"),
    2024: ("2024-03-11", "2024-04-09"),
    2025: ("2025-03-01", "2025-03-30"),
    2026: ("2026-02-18", "2026-03-19"),
    2027: ("2027-02-08", "2027-03-09"),
    2028: ("2028-01-28", "2028-02-26"),
    2029: ("2029-01-16", "2029-02-14"),
    2030: ("2030-01-06", "2030-02-04")
}

def get_ramadan_dates_safe(year):
    if year in ramadan_dict:
        start, end = ramadan_dict[year]
        return pd.to_datetime(start), pd.to_datetime(end)
    else:
        st.warning(f"⚠️ Ramadan {year} non défini.")
        return None, None

df['is_ramadan'] = 0
for year in df['date_achat'].dt.year.unique():
    start, end = get_ramadan_dates_safe(year)
    if start and end:
        mask = (df['date_achat'] >= start) & (df['date_achat'] <= end)
        df.loc[mask, 'is_ramadan'] = 1

# VACANCES SCOLAIRES
vacances_scolaires = {
    2022: [("2022-10-15", "2022-11-01"), ("2022-12-19", "2023-01-01"),
           ("2023-02-06", "2023-02-12"), ("2023-03-20", "2023-04-02")],
    2023: [("2023-10-16", "2023-11-01"), ("2023-12-18", "2024-01-01"),
           ("2024-02-05", "2024-02-11"), ("2024-03-18", "2024-03-31")],
    2024: [("2024-10-18", "2024-11-04"), ("2024-12-23", "2025-01-05"),
           ("2025-02-21", "2025-03-10"), ("2025-04-18", "2025-05-05")],
    2025: [("2025-10-27", "2025-11-02"), ("2025-12-22", "2026-01-04"),
           ("2026-02-02", "2026-02-08"), ("2026-03-16", "2026-03-29")],
    2026: [("2026-10-24", "2026-11-01"), ("2026-12-21", "2027-01-03"),
           ("2027-02-01", "2027-02-07"), ("2027-03-15", "2027-03-28")],  # estimation
    2027: [("2027-10-23", "2027-11-01"), ("2027-12-20", "2028-01-02"),
           ("2028-01-31", "2028-02-06"), ("2028-03-13", "2028-03-26")]   # estimation
}

df['is_vacances'] = 0
for year, periods in vacances_scolaires.items():
    for start, end in periods:
        mask = (df['date_achat'] >= pd.to_datetime(start)) & (df['date_achat'] <= pd.to_datetime(end))
        df.loc[mask, 'is_vacances'] = 1


df.dropna(inplace=True)

# LSTM PRÉDICTION
feature_scaler = MinMaxScaler()
target_scaler = MinMaxScaler()
X_scaled = feature_scaler.fit_transform(df[features_used])
y_scaled = target_scaler.fit_transform(df[['revenu']])

X_seq, y_seq = [], []
for i in range(len(X_scaled) - SEQ_LEN):
    X_seq.append(X_scaled[i:i + SEQ_LEN])
    y_seq.append(y_scaled[i + SEQ_LEN])
X_seq, y_seq = np.array(X_seq), np.array(y_seq)

split_index = int(0.8 * len(X_seq))
X_train, X_test = X_seq[:split_index], X_seq[split_index:]
y_train, y_test = y_seq[:split_index], y_seq[split_index:]

y_pred = model.predict(X_test)
y_test_inv = target_scaler.inverse_transform(y_test)
y_pred_inv = target_scaler.inverse_transform(y_pred)

mae = mean_absolute_error(y_test_inv, y_pred_inv)
rmse = np.sqrt(mean_squared_error(y_test_inv, y_pred_inv))
r2 = r2_score(y_test_inv, y_pred_inv)
accuracy = np.mean(np.abs((y_pred_inv - y_test_inv) / y_test_inv) < 0.1)

# METRIQUES
st.subheader("📊 Évaluation du Modèle")
col1, col2, col3, col4 = st.columns(4)
col1.metric("MAE", f"{mae:,.2f} TND")
col2.metric("RMSE", f"{rmse:,.2f} TND")
col3.metric("R²", f"{r2:.2f}")
col4.metric("Accuracy ±10%", f"{accuracy * 100:.2f}%")

# PRÉVISION FUTURE
st.subheader(f"🔮 Prévision des {nb_jours_pred} prochains jours")
future_preds = []
current_seq = X_seq[-1]
for _ in range(nb_jours_pred):
    pred = model.predict(current_seq.reshape(1, SEQ_LEN, -1))
    future_preds.append(pred[0][0])
    current_seq = np.concatenate([current_seq[1:], [current_seq[-1]]])

future_preds_inv = target_scaler.inverse_transform(np.array(future_preds).reshape(-1, 1))
future_dates = [df['date_achat'].max() + timedelta(days=i+1) for i in range(nb_jours_pred)]

fig, ax = plt.subplots(figsize=(10, 4))
ax.plot(future_dates, future_preds_inv, marker='o', linestyle='--', color='orange')
ax.set_title("Prévision des revenus futurs")
ax.grid(True)
ax.tick_params(axis='x', rotation=45)
st.pyplot(fig)

# JOURS FÉRIÉS
st.subheader("🗕 Jours Fériés")
selected_year = st.selectbox("Année :", sorted(feries_data.keys()))
ferie_df = pd.DataFrame(feries_data[selected_year])
st.dataframe(ferie_df)

if st.button("🔁 Recharger les jours fériés"):
    if os.path.exists(FERIES_FILE):
        os.remove(FERIES_FILE)
    st.toast("⏳ Mise à jour en cours...", icon="🔄")
    st.experimental_rerun()

# CALENDRIER VACANCES SCOLAIRES
st.subheader("📅 Calendrier : Jours Normaux vs Vacances Scolaires")

df_calendar = df[['date_achat', 'is_vacances']].copy()
df_calendar['jour'] = df_calendar['date_achat'].dt.strftime('%A %d-%m-%Y')
df_calendar['type'] = df_calendar['is_vacances'].map({0: 'Jour normal', 1: 'Vacances scolaires'})

# Filtrer sur une année choisie
selected_year_vac = st.selectbox("Choisir une année à afficher :", sorted(df['date_achat'].dt.year.unique()), key="cal_vac")

filtered_df = df_calendar[df_calendar['date_achat'].dt.year == selected_year_vac].copy()
filtered_df.reset_index(drop=True, inplace=True)

st.dataframe(filtered_df[['jour', 'type']], height=400, use_container_width=True)


# COMPARAISONS
st.subheader("Comparaisons")
col5, col6 = st.columns(2)
with col5:
    fig_r = plt.figure()
    sns.boxplot(x='is_ramadan', y='revenu', data=df)
    plt.xticks([0, 1], ['Hors Ramadan', 'Ramadan'])
    plt.title("Impact Ramadan")
    st.pyplot(fig_r)

with col6:
    fig_f = plt.figure()
    sns.boxplot(x='jour_ferie', y='revenu', data=df)
    plt.xticks([0, 1], ['Jour normal', 'Jour férié'])
    plt.title("Impact Jours Fériés")
    st.pyplot(fig_f)


# Analyse évènementielle filtrable
st.subheader("Analyse évènementielle filtrable")
filtre = st.radio("🔍 Filtrer par :", options=[
    "Aucun filtre",
    "Ramadan",
    "Vacances scolaires",
    "Jours fériés",
    "Weekends"
])

filtered_df = df.copy()

if filtre == "Ramadan":
    filtered_df = df[df['is_ramadan'] == 1]
elif filtre == "Vacances scolaires":
    if 'is_vacances' in df.columns:
        filtered_df = df[df['is_vacances'] == 1]
    else:
        st.warning("🚫 La colonne 'is_vacances' est absente. Vérifie l'intégration des vacances scolaires.")
elif filtre == "Jours fériés":
    filtered_df = df[df['jour_ferie'] == 1]
elif filtre == "Weekends":
    filtered_df = df[df['is_weekend'] == 1]

st.markdown(f"🎯 **{len(filtered_df)}** jours trouvés avec filtre : **{filtre}**")
st.dataframe(filtered_df[['date_achat', 'revenu'] + 
                         [col for col in filtered_df.columns if col.startswith('is_') or col.startswith('jour_')]])

