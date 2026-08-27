# VI. DÉPLOIEMENT INTERACTIF (STREAMLIT)
# Fichier : app.py

import streamlit as st
import pandas as pd
import numpy as np
import joblib
import warnings
warnings.filterwarnings('ignore')

# Configuration de la page
st.set_page_config(
    page_title="Prédiction Efficacité Joueur",
    page_icon="⚽",
    layout="wide"
)

# --- En-tête avec le nom de l'école ---
st.markdown("""
<div style="background-color: #1a237e; padding: 10px 20px; border-radius: 10px; text-align: center; margin-bottom: 20px;">
    <h2 style="color: white; margin: 0;">🏫 INSSEDS — Statistique, Économétrie, Data Science</h2>
    <p style="color: #e0e0e0; margin: 5px 0 0 0;">Mini-projet Machine Learning & Deep Learning</p>
</div>
""", unsafe_allow_html=True)

st.title("⚽ Prédiction de l'Efficacité d'un Joueur de Football")
st.markdown("---")

# Charger le modèle et les données
@st.cache_data
def load_data():
    df = pd.read_csv('Premier_League_fr.csv')
    return df

@st.cache_resource
def load_model():
    model = joblib.load('best_elasticnet.pkl')
    scaler = joblib.load('scaler.pkl')
    return model, scaler

# Chargement
df = load_data()
model, scaler = load_model()

# Sidebar
st.sidebar.title("⚙️ Paramètres")
option = st.sidebar.selectbox(
    "Choisissez une option :",
    ["📋 Prédiction d'un joueur existant", "🎯 Simulation de statistiques"]
)

# Option 1 : Prédiction d'un joueur existant
if option == "📋 Prédiction d'un joueur existant":
    st.header("📋 Prédiction d'un joueur existant")
    
    joueurs = df['Joueur'].tolist()
    selected_player = st.selectbox("Sélectionnez un joueur :", joueurs)
    
    if selected_player:
        player_data = df[df['Joueur'] == selected_player].iloc[0]
        
        col1, col2 = st.columns(2)
        
        with col1:
            st.subheader("📊 Statistiques du joueur")
            st.write(f"**Equipe :** {player_data['Equipe']}")
            st.write(f"**Poste :** {player_data['Poste']}")
            st.write(f"**Apparitions :** {player_data['Apparitions']}")
            st.write(f"**Minutes jouées :** {player_data['Minutes']}")
            st.write(f"**Buts :** {player_data['Buts']}")
            st.write(f"**Passes décisives :** {player_data['Passes_Decisives']}")
            st.write(f"**Buts/90 :** {player_data['Buts_Par_90']:.2f}")
            st.write(f"**Passes/90 :** {player_data['Passes_Decisives_Par_90']:.2f}")
            st.write(f"**Score discipline :** {player_data['Score_Discipline']}")
            st.write(f"**Note réelle :** {player_data['Note_Efficacite']:.2f}")
        
        with col2:
            st.subheader("📈 Prédiction du modèle")
            
            # Créer les features
            features = np.array([[
                player_data['Apparitions'],
                player_data['Minutes'],
                player_data['Minutes_Par_Apparition'],
                player_data['Buts'],
                player_data['Passes_Decisives'],
                player_data['Contributions_But'],
                player_data['Buts_Par_90'],
                player_data['Passes_Decisives_Par_90'],
                player_data['Contributions_But_Par_90'],
                player_data['Minutes_Par_But'],
                player_data['Minutes_Par_Passe_Decisive'],
                player_data['Cartons_Jaunes'],
                player_data['Cartons_Rouges'],
                player_data['Score_Discipline'],
                player_data['Clean_Sheets'],
                player_data['Pourcentage_Clean_Sheets'],
                player_data['Rang_Buts'],
                player_data['Rang_Passes_Decisives'],
                player_data['Rang_Contributions_But'],
                player_data['Rang_Clean_Sheets'],
                player_data['Rang_Efficacite'],
                player_data['Niveau_Championnat']
            ]])
            
            # Standardiser et prédire
            features_scaled = scaler.transform(features)
            prediction = model.predict(features_scaled)[0]
            
            st.metric("Note réelle", f"{player_data['Note_Efficacite']:.2f}")
            st.metric("Note prédite", f"{prediction:.2f}")
            st.metric("Écart", f"{prediction - player_data['Note_Efficacite']:.2f}")
            
            st.subheader("📊 Jauge de performance")
            st.progress(min(prediction / 3.0, 1.0))

# Option 2 : Simulation de statistiques
else:
    st.header("🎯 Simulation de statistiques")
    st.write("Ajustez les paramètres ci-dessous pour simuler un nouveau joueur :")
    
    col1, col2 = st.columns(2)
    
    with col1:
        poste = st.selectbox("Poste :", ["ATT", "MIL", "DEF", "GAR"])
        buts_90 = st.slider("Buts par 90 minutes :", 0.0, 1.5, 0.3, 0.01)
        passes_90 = st.slider("Passes décisives par 90 minutes :", 0.0, 1.0, 0.1, 0.01)
    
    with col2:
        discipline = st.slider("Score de discipline (0 = excellent) :", 0, 15, 5)
        clean_sheets = st.slider("Pourcentage de clean sheets :", 0, 100, 30)
        minutes = st.slider("Minutes jouées :", 500, 3500, 2500, 100)
        apparitions = st.slider("Apparitions :", 10, 40, 30, 1)
    
    # Construire les features
    features = np.array([[
        apparitions,
        minutes,
        minutes / apparitions if apparitions > 0 else 0,
        buts_90 * minutes / 90,
        passes_90 * minutes / 90,
        (buts_90 * minutes / 90) + (passes_90 * minutes / 90),
        buts_90,
        passes_90,
        buts_90 + passes_90,
        minutes / (buts_90 * minutes / 90) if buts_90 > 0 else 9999,
        minutes / (passes_90 * minutes / 90) if passes_90 > 0 else 9999,
        0,
        0,
        discipline,
        clean_sheets * apparitions / 100,
        clean_sheets,
        25,
        25,
        25,
        25,
        25,
        1
    ]])
    
    # Standardiser et prédire
    features_scaled = scaler.transform(features)
    prediction = model.predict(features_scaled)[0]
    
    st.markdown("---")
    col1, col2, col3 = st.columns(3)
    
    with col1:
        st.metric("Note d'efficacité prédite", f"{prediction:.2f}")
    
    with col2:
        if prediction >= 2.0:
            categorie = "🌟 Classe mondiale"
        elif prediction >= 1.5:
            categorie = "⭐ Elite"
        elif prediction >= 0.8:
            categorie = "👍 Excellent"
        else:
            categorie = "📈 En développement"
        st.metric("Catégorie", categorie)
    
    with col3:
        st.metric("Poste sélectionné", poste)

# --- Pied de page ---
st.markdown("---")
st.markdown("""
<div style="text-align: center; color: #666; font-size: 12px;">
    <p>🏫 INSSEDS — Statistique, Économétrie, Data Science | Mini-projet Machine Learning & Deep Learning</p>
    <p>© 2026 — Tous droits réservés</p>
</div>
""", unsafe_allow_html=True)