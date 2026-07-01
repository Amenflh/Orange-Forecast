import streamlit as st
import pandas as pd
import pickle
import os

st.set_page_config(page_title="Chatbot Orange", layout="wide")
st.title("🤖 Assistant Intelligent – Orange 🇹🇳")

# Chargement des données pour répondre aux questions
DATA_PATH = "data/Data amen allah.xlsx"
FERIES_FILE = "feries_calendarific.pkl"

if os.path.exists(DATA_PATH):
    df = pd.read_excel(DATA_PATH)
    df['date_achat'] = pd.to_datetime(df['date_achat'])
else:
    st.error("⚠️ Fichier de données introuvable.")
    st.stop()

accuracy = None
if "accuracy" in st.session_state:
    accuracy = st.session_state.accuracy

# Historique des messages
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []

user_input = st.chat_input("Posez votre question ici...")

if user_input:
    st.session_state.chat_history.append({"role": "user", "content": user_input})
    q = user_input.lower()
    response = ""

    
    #  PARTIE A – Questions sur les événements
   

    if "ramadan" in q:
        mean_ramadan = df[df["is_ramadan"] == 1]["revenu"].mean()
        mean_normal = df[df["is_ramadan"] == 0]["revenu"].mean()
        diff = mean_normal - mean_ramadan
        response = (
            "Le Ramadan est intégré via un dictionnaire annuel (2020–2030). "
            "On détecte automatiquement les jours et on les marque dans `is_ramadan`.\n\n"
            f"📉 Impact observé : En moyenne, le revenu baisse d’environ **{diff:.2f} TND** pendant Ramadan."
        )

    elif "férié" in q or "ferie" in q:
        response = (
            "Les jours fériés proviennent de l'API Calendarific et sont enregistrés dans `jour_ferie`.\n\n"
            "Les jours fériés incluent :\n"
            "✔ Fêtes nationales\n✔ Fêtes religieuses mobiles (Eid, Mawlid…)\n✔ Journées administratives officielles"
        )

    elif "vacance" in q:
        response = (
            "Les vacances scolaires sont ajoutées manuellement via un dictionnaire d'intervalles par année. "
            "Elles sont stockées dans la colonne `is_vacances`.\n"
            "Elles peuvent influencer le revenu selon le comportement des clients (déplacements, baisse d’activité, etc.)."
        )

    elif "weekend" in q:
        mean_wk = df[df["is_weekend"] == 1]["revenu"].mean()
        mean_week = df[df["is_weekend"] == 0]["revenu"].mean()
        response = (
            "Les weekends sont automatiquement détectés (samedi/dimanche) grâce à `is_weekend`.\n\n"
            f"📊 Revenu moyen weekend : **{mean_wk:.2f} TND**\n"
            f"📊 Revenu moyen jours ouvrables : **{mean_week:.2f} TND**"
        )


    #  PARTIE B – Questions avancées sur le revenu


    elif "derni" in q and "revenu" in q:
        last_rev = df["revenu"].iloc[-1]
        last_date = df["date_achat"].iloc[-1].date()
        response = f"📅 Le dernier revenu enregistré ({last_date}) est de **{last_rev:,.2f} TND**."

    elif "moyen" in q and "revenu" in q:
        mean_rev = df["revenu"].mean()
        response = f"📊 Le revenu moyen global est de **{mean_rev:,.2f} TND**."

    elif "tendance" in q or "trend" in q:
        diff = df["revenu"].iloc[-30:].mean() - df["revenu"].iloc[-90:].mean()
        arrow = "📈" if diff > 0 else "📉"
        response = (
            f"Analyse de tendance sur 90→30 derniers jours :\n\n"
            f"{arrow} Variation moyenne : **{diff:.2f} TND**\n"
            f"{arrow} Le revenu est actuellement en **{'hausse' if diff>0 else 'baisse'}**."
        )

    elif "max" in q:
        max_val = df["revenu"].max()
        max_date = df.loc[df["revenu"].idxmax(), "date_achat"].date()
        response = f"🔝 Le revenu maximum est **{max_val:,.2f} TND**, enregistré le **{max_date}**."

    elif "min" in q:
        min_val = df["revenu"].min()
        min_date = df.loc[df["revenu"].idxmin(), "date_achat"].date()
        response = f"🔻 Le revenu minimum est **{min_val:,.2f} TND**, enregistré le **{min_date}**."

    elif "mois" in q and "revenu" in q:
        df["month"] = df["date_achat"].dt.month
        monthly_mean = df.groupby("month")["revenu"].mean()
        best_month = monthly_mean.idxmax()
        response = (
            "📅 Revenu moyen par mois :\n\n" +
            "\n".join([f"• Mois {m} → {v:.2f} TND" for m, v in monthly_mean.items()]) +
            f"\n\n✨ Le mois le plus performant est : **{best_month}**"
        )

    elif "ann" in q and "revenu" in q:
        df["year"] = df["date_achat"].dt.year
        annual_mean = df.groupby("year")["revenu"].mean()
        best_year = annual_mean.idxmax()
        response = (
            "📆 Revenu moyen annuel :\n\n" +
            "\n".join([f"• {y} → {v:.2f} TND" for y, v in annual_mean.items()]) +
            f"\n\n🏆 L'année la plus performante est : **{best_year}**"
        )

    elif "impact" in q and ("revenu" in q):
        response = (
            "📌 Voici les principaux facteurs impactant le revenu :\n\n"
            "1️⃣ **Ramadan** → baisse significative observée les 10 derniers jours\n"
            "2️⃣ **Weekends** → baisse modérée\n"
            "3️⃣ **Jours fériés** → chute notable selon le type de fête\n"
            "4️⃣ **Vacances scolaires** → effet variable selon la période\n"
            "5️⃣ **Saisonnalité mensuelle** → hausse en début et fin d’année\n"
            "6️⃣ **Tendances à long terme** → effet marketing, promotions, climat social\n\n"
            "Le modèle LSTM intègre ces effets grâce aux features enrichies."
        )


    # PARTIE C – Prévisions
    

    elif "prévision" in q or "prediction" in q:
        nb = st.session_state.get("nb_jours_pred", None)
        response = (
            "Le modèle de prévision utilise un LSTM et génère des prédictions en mode récursif.\n"
            f"Vous avez actuellement configuré **{nb} jours** de prévision."
        )

    
    #  PARTIE D – Calendriers
    

    elif "calendrier" in q:
        response = (
            "Le calendrier inclut :\n"
            "📆 Jours normaux\n"
            "🕌 Ramadan\n"
            "🎉 Jours fériés (API Calendarific)\n"
            "🏖 Vacances scolaires\n"
            "🟡 Weekends\n\n"
            "Ce calendrier est affiché dans l’interface Streamlit."
        )

    elif "jour spécial" in q or "événement" in q:
        response = (
            "Les jours spéciaux détectés dans les données sont :\n"
            "✔ Jours fériés\n"
            "✔ Ramadan\n"
            "✔ Vacances scolaires\n"
            "✔ Weekends\n"
            "Ces facteurs sont intégrés dans les features du modèle LSTM."
        )

   
    #  PARTIE E – Dataset et méthodologie
   

    elif "type" in q and "dataset" in q:
        response = (
            "Le dataset est une **série chronologique temporelle** contenant :\n"
            "📌 Date du jour\n"
            "📌 Revenu journalier\n"
            "📌 Variables dérivées (J-1, J-7, rolling mean, etc.)\n"
            "📌 Événements (Ramadan, weekends, vacances, jours fériés)"
        )

    elif "crisp" in q:
        response = "La méthodologie suivie est CRISP-DM : compréhension, préparation, modélisation, évaluation, déploiement."

    #  Fallback par défaut

    else:
        response = (
            "Je ne reconnais pas cette question. Vous pouvez me demander :\n"
            "• Impact du Ramadan / weekend / fériés\n"
            "• Variation du revenu\n"
            "• Prévision des prochains jours\n"
            "• Revenu par mois / année\n"
            "• Dataset utilisé\n"
            "• Métriques du modèle\n"
            "• Calendrier des événements\n"
        )

    st.session_state.chat_history.append({"role": "bot", "content": response})

for message in st.session_state.chat_history:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])
