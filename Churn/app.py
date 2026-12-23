# ==========================
# Interface Streamlit - Prédiction du Churn
# ==========================
import streamlit as st
import pandas as pd
import numpy as np
import joblib

# Configuration de la page pour une largeur étendue
st.set_page_config(
    layout="wide",
    page_title="Prédiction Churn - Algérie Télécom",
    page_icon="📊"
)

# CSS personnalisé pour la mise en forme bleue
st.markdown("""
<style>
    .main-title {
        color: #1E3A8A;
        font-size: 2rem;
        font-weight: bold;
        text-align: center;
        margin-bottom: 1rem;
    }
    .section-header {
        color: #1E3A8A;
        font-size: 1.8rem;
        font-weight: bold;
        border-bottom: 2px solid #3B82F6;
        padding-bottom: 0.5rem;
        margin-top: 2rem;
    }
        /* Cartes de catégories */
    .category-card {
        background: linear-gradient(135deg, #f5f7fa 0%, #c3cfe2 100%);
        padding: 1.5rem;
        border-radius: 15px;
        margin-bottom: 1.5rem;
        border: 1px solid #e5e7eb;
        transition: transform 0.2s, box-shadow 0.2s;
    }
    
    .category-card:hover {
        transform: translateY(-2px);
        box-shadow: 0 5px 15px rgba(0, 0, 0, 0.1);
    }
    
    .category-title {
        color: #1E3A8A;
        font-size: 1.2rem;
        font-weight: 700;
        margin-bottom: 1rem;
        display: flex;
        align-items: center;
        gap: 0.5rem;
    }
    
    .category-icon {
        font-size: 1.5rem;
    }
    
    /* Inputs personnalisés */
    .stSelectbox > div > div {
        background-color: white;
        border-radius: 10px;
        border: 2px solid #E5E7EB;
        transition: border-color 0.3s;
    }
    
    .stSelectbox > div > div:focus-within {
        border-color: #667eea;
        box-shadow: 0 0 0 3px rgba(102, 126, 234, 0.1);
    }
    
    .stNumberInput > div > div > input {
        border-radius: 10px;
        border: 2px solid #E5E7EB;
        transition: border-color 0.3s;
    }
    
    .stNumberInput > div > div > input:focus {
        border-color: #667eea;
        box-shadow: 0 0 0 3px rgba(102, 126, 234, 0.1);
    }
    
    .description {
        color: #1E40AF;
        font-size: 0.8rem;
        text-align: center;
        margin-bottom: 2rem;
    }
    .stButton button {
        background-color: #1E3A8A;
        color: white;
        font-weight: bold;
        border: none;
        padding: 0.5rem 2rem;
        border-radius: 10px;
        font-size: 1.1rem;
    }
    .stButton button:hover {
        background-color: #1D4ED8;
        color: white;
    }
    .prediction-result {
        text-align: center;
        padding: 1.5rem;
        border-radius: 10px;
        margin: 1rem 0;
    }
    .card {
        background-color: #F0F9FF;
        padding: 1.5rem;
        border-radius: 10px;
        border-left: 4px solid #3B82F6;
        margin: 1rem 0;
    }
</style>
""", unsafe_allow_html=True)

# Charger le modèle, le scaler et les colonnes d'entraînement
model = joblib.load("xgboost_churn_model.pkl") 
scaler = joblib.load("scaler.pkl")
train_cols = joblib.load("train_columns.pkl")

# Header avec logo et titre
col1, col2, col3 = st.columns([1, 2, 1])
with col2:
    st.markdown('<div class="main-title">Prédiction du Churn - Algérie Télécom</div>', unsafe_allow_html=True)
with col3:
    try: 
        st.image("Logo_Algérie_Télécom.svg", width=150)
    except:
        st.image("https://via.placeholder.com/150x150/1E3A8A/FFFFFF?text=AT", width=150)

# Description
st.markdown("""
<div class="description">
Cette application permet de prédire si un client est susceptible de <strong>résilier son abonnement (Churn)</strong> 
en fonction de ses informations contractuelles, comportementales et de satisfaction.
</div>
""", unsafe_allow_html=True)

# ==========================
# Formulaire
# ==========================
st.markdown('<div class="form-section">', unsafe_allow_html=True)

# Catégorie 1: Informations Générales
st.markdown("""
<div class="category-card">
    <div class="category-title">
        <span class="category-icon">👤</span>
        Informations Générales
    </div>
</div>
""", unsafe_allow_html=True)

col1, col2, col3 = st.columns(3)
with col1:
    dot_abonnement = st.selectbox("DOT Abonnement", ["ALGER EST", "ALGER CENTRE", "ORAN", "BLIDA", "BOUMERDES", "MEDEA", "TIZI OUZOU"])
with col2:
    desc_client = st.selectbox("Type de client", ["Ordinary customer", "Company", "Association", "STARTUP"])
with col3:
    sexe = st.selectbox("Sexe", ["Homme", "Femme"])

col1, col2, col3 = st.columns(3)
with col1:
    age = st.number_input("Âge", min_value=18, max_value=100, value=30)
with col2:
    situation = st.selectbox("Situation familiale", ["Célibataire", "Marié", "Divorcé", "Inconnu"])
with col3:
    tenure = st.number_input("Durée d'abonnement (mois)", min_value=0, max_value=200, value=12)

# Catégorie 2: Informations Contractuelles
st.markdown("""
<div class="category-card">
    <div class="category-title">
        <span class="category-icon">📝</span>
        Informations Contractuelles
    </div>
</div>
""", unsafe_allow_html=True)

col1, col2, col3 = st.columns(3)
with col1:
    type_contrat = st.selectbox("Type de contrat", ["Mensuel", "Annuel", "Personnalisé"])
with col2:
    offer_simplified = st.selectbox("Offre simplifiée", ["ADSL", "FTTH", "VDSL", "SHDSL", "Autre"])
with col3:
    telecom_type = st.selectbox("Type de service télécom", ["xDSL", "FTTx"])

col1, col2 = st.columns(2)
with col1:
    charges_mois = st.number_input("Charges mensuelles (DA)", min_value=0, max_value=20000, value=1500)
with col2:
    frais_internationaux = st.number_input("Frais internationaux (DA)", min_value=0, max_value=1000, value=50)

# Catégorie 3: Usage et Consommation
st.markdown("""
<div class="category-card">
    <div class="category-title">
        <span class="category-icon">📞</span>
        Usage et Consommation
    </div>
</div>
""", unsafe_allow_html=True)

col1, col2, col3 = st.columns(3)
with col1:
    appels_locaux = st.number_input("Appels locaux", min_value=0, max_value=500, value=50)
with col2:
    minutes_locales = st.number_input("Minutes locales", min_value=0, max_value=2000, value=300)
with col3:
    appels_internationaux = st.number_input("Appels internationaux", min_value=0, max_value=100, value=5)

col1, col2 = st.columns(2)
with col1:
    minutes_internationales = st.number_input("Minutes internationales", min_value=0, max_value=500, value=20)
with col2:
    telechargements = st.number_input("Téléchargements moyens (Go)", min_value=0, max_value=500, value=10)

# Catégorie 4: Satisfaction et Service Client
st.markdown("""
<div class="category-card">
    <div class="category-title">
        <span class="category-icon">⭐</span>
        Satisfaction et Service Client
    </div>
</div>
""", unsafe_allow_html=True)

col1, col2, col3 = st.columns(3)
with col1:
    satisfaction_score = st.number_input("Score de satisfaction (0-10)", min_value=0, max_value=10, value=6)
with col2:
    nombre_reclamations = st.number_input("Nombre de réclamations", min_value=0, max_value=20, value=2)
with col3:
    serviceclient_temps = st.number_input("Temps service client (min)", min_value=0, max_value=200, value=30)

engagement_score = st.slider("Score d'engagement", min_value=0.0, max_value=1.0, value=0.5, step=0.01)

st.markdown('</div>', unsafe_allow_html=True)

# ==========================
# Préparation des données
# ==========================
input_data = pd.DataFrame({
    "DOT Abonnement": [dot_abonnement],
    "Description Customer L2_Nom du Catégorie level 2": [desc_client],
    "Charges/Mois": [charges_mois],
    "Âge": [age],
    "Situation": [situation],
    "Tenure (mois)": [tenure],
    "Type de contrat": [type_contrat],
    "Appels Locaux": [appels_locaux],
    "Minutes Internationales": [minutes_internationales],
    "Minutes Locales": [minutes_locales],
    "Appels Internationaux": [appels_internationaux],
    "Frais internationaux supplémentaires": [frais_internationaux],
    "Téléchargements mensuels moyens en Go": [telechargements],
    "Satisfaction_Score": [satisfaction_score],
    "Nombre_Reclamations": [nombre_reclamations],
    "ServiceClient_Temps": [serviceclient_temps],
    "Engagement_Score": [engagement_score],
    "Offer_Simplified": [offer_simplified],
    "Sexe": [sexe],
    "Telecom type_SERVICE / PRODUIT": [telecom_type]
})

# Encodage et alignement
input_data_encoded = pd.get_dummies(input_data, drop_first=True)
input_data_final = input_data_encoded.reindex(columns=train_cols, fill_value=0)

# Normalisation
numeric_features_from_train = [col for col in train_cols if col in scaler.feature_names_in_]
if numeric_features_from_train:
    scaler_columns = [col for col in numeric_features_from_train if col in input_data_final.columns]
    if scaler_columns:
        input_data_final[scaler_columns] = scaler.transform(input_data_final[scaler_columns])

# ==========================
# 3. Prédiction
# ==========================
st.markdown("""
<div style="text-align: center; margin: 2rem 0;">
""", unsafe_allow_html=True)

if st.button("Prédire le churn", use_container_width=True):
    try:
        prob = model.predict_proba(input_data_final)[:, 1][0]
        pred = model.predict(input_data_final)[0]

        st.markdown('<div class="section-header">🔍 Résultat de la prédiction</div>', unsafe_allow_html=True)
        
        if pred == 1:
             st.markdown(f"""
            <div class="prediction-result" style="background-color: #FEF2F2; border: 2px solid #DC2626;">
                <h3 style="color: #DC2626;">⚠️ Le client est <strong>à risque de churn</strong></h3>
                <p style="color: #B91C1C; font-size: 1.2rem;">Probabilité de churn : <strong>{prob:.2%}</strong></p>
            </div>
            """, unsafe_allow_html=True)
        else:
            st.markdown(f"""
            <div class="prediction-result" style="background-color: #F0FDF4; border: 2px solid #16A34A;">
                <h3 style="color: #16A34A;">✅ Le client est <strong>fidèle</strong></h3>
                <p style="color: #15803D; font-size: 1.2rem;">Probabilité de fidélité : <strong>{1-prob:.2%}</strong></p>
            </div>
            """, unsafe_allow_html=True)
            
    except Exception as e:
        st.error(f"Erreur lors de la prédiction: {str(e)}")
        st.info("Vérifiez que les noms des colonnes dans votre modèle correspondent à ceux utilisés pendant l'entraînement.")

st.markdown("</div>", unsafe_allow_html=True)

# Footer
st.markdown("""
<div style="text-align: center; color: #6B7280; margin-top: 3rem; padding: 1rem; border-top: 1px solid #E5E7EB;">
    <p>Application de prédiction du Churn - Algérie Télécom © 2025</p>
</div>
""", unsafe_allow_html=True)