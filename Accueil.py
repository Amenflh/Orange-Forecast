import streamlit as st
import pandas as pd
import os

# CONFIGURATION GÉNÉRALE
st.set_page_config(
    page_title="Dashboard Orange Tunisie",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded"
)

# HEADER
col1, col2 = st.columns([0.2, 0.8])
with col1:
    st.image("C:/Users/msi/Desktop/revenue_forecast_streamlit/orange.png", width=120)
with col2:
    st.title("Dashboard Orange Tunisie")
    st.markdown("Analyse et prévision des revenus")

st.markdown("---")

# MENU DANS SIDEBAR
st.sidebar.title("📌 Menu de navigation")
st.sidebar.markdown("Utilisez les pages ci-dessous :")
st.sidebar.markdown("""
- 📈 **Prévision des résultats**
- 🤖 **Chatbot intelligent** """)

# INTRODUCTION
st.subheader("📢 Bienvenue !")
st.markdown("""
Cette application interactive permet de :

1. **Prévoir les revenus Orange Tunisie** grâce à un modèle LSTM.
2. **Analyser l’impact** des jours fériés, vacances scolaires et Ramadan sur le revenu.
3. **Poser des questions** directement à un chatbot intelligent.

**💡 Astuce :** Utilisez le menu latéral pour naviguer entre les pages.
""")

# APERÇU DES DONNÉES
DATA_PATH = "data/Data amen allah.xlsx"

if os.path.exists(DATA_PATH):
    df = pd.read_excel(DATA_PATH)
    df['date_achat'] = pd.to_datetime(df['date_achat'])
    last_date = df['date_achat'].max().strftime("%d %B %Y")
    last_revenu = df['revenu'].iloc[-1]

    st.markdown("### 📅 Dernières données enregistrées")
    col1, col2 = st.columns(2)
    col1.metric("📆 Dernière date", last_date)
    col2.metric("💰 Dernier revenu", f"{last_revenu:,.2f} TND")

else:
    st.warning(" Aucune donnée trouvée. Vérifiez le dossier `data/`.")

# APERÇU DES PAGES
st.markdown("### Aperçu des pages disponibles")
col1, col2 = st.columns(2)

with col1:
    st.info("📈 **Prévision des résultats**\n\nVisualisez les prévisions futures, comparez l'impact des événements et analysez les tendances.")
with col2:
    st.success("🤖 **Chatbot intelligent**\n\nPosez vos questions sur Ramadan, jours fériés, vacances et revenus.")

st.markdown("---")
st.caption("© 2025 Orange Tunisie – Application interne")
