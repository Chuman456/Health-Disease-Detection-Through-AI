# healthcare_multiagent_langchain.py

import streamlit as st
import pandas as pd
import requests
from sklearn.naive_bayes import GaussianNB
from sklearn.preprocessing import LabelEncoder
from langchain.agents import Tool, initialize_agent
from langchain.llms import OpenAI
from dotenv import load_dotenv
import os
load_dotenv()

OPENAI_api_key = os.getenv("OPENAI_API_KEY")

# ============================
# Load & Train ML Model
# ============================
@st.cache_resource
def train_model():
    df = pd.read_csv("Training.csv")  # Kaggle dataset
    df = df.fillna(0)
    X = df.drop(columns=["prognosis"])
    y = df["prognosis"]
    le = LabelEncoder()
    y_encoded = le.fit_transform(y)
    model = GaussianNB()
    model.fit(X, y_encoded)
    return model, le, list(X.columns)

model, label_encoder, symptom_columns = train_model()

# ============================
# Agent 1: Symptom Classifier
# ============================
def classify_symptoms(symptoms_list):
    emergency_symptoms = ["chest_pain", "shortness_of_breath", "unconscious", "severe_bleeding"]
    critical_symptoms = ["severe_headache", "high_fever", "severe_dehydration"]
    if any(s in emergency_symptoms for s in symptoms_list):
        return "EMERGENCY"
    elif any(s in critical_symptoms for s in symptoms_list):
        return "CRITICAL"
    return "GENERAL"

# ============================
# Agent 2: Disease Predictor
# ============================
def predict_disease(symptoms_list):
    input_data = [0] * len(symptom_columns)
    for s in symptoms_list:
        if s in symptom_columns:
            input_data[symptom_columns.index(s)] = 1
    prediction = model.predict([input_data])[0]
    disease = label_encoder.inverse_transform([prediction])[0]
    return disease

# ============================
# Agent 3: Treatment & Advice
# ============================
def get_treatment_and_advice(disease, category):
    if category == "GENERAL":
        return f"Suggested: Rest, fluids, basic OTC medicine for {disease}. Consult a GP if symptoms persist."
    elif category == "CRITICAL":
        return f"Suggested: Urgent medical checkup for {disease}. Visit hospital soon."
    else:
        return f"Suggested: Call emergency services immediately for {disease}."

# ============================
# Agent 4: Hospital Finder (OSM)
# ============================
def find_hospitals_osm(location, hospital_type="general", limit=10):
    query = f"{hospital_type} hospital in {location}"
    url = f"https://nominatim.openstreetmap.org/search?q={query}&format=json"
    headers = {"User-Agent": "healthcare-app/1.0 (your@email.com)"}
    response = requests.get(url, headers=headers)
    try:
        data = response.json()
    except Exception as e:
        st.error(f"OSM API error: {e}")
        st.write("Raw response text:", response.text)
        return ["Error: Could not decode OSM response."]
    hospitals = []
    for r in data[:limit]:
        name = r.get("display_name", "Unknown Hospital")
        lat = r.get("lat")
        lon = r.get("lon")
        hospitals.append(f"{name} (Lat: {lat}, Lon: {lon})")
    return hospitals

# ============================
# Geocode Location
# ============================
def geocode_location(location):
    url = f"https://nominatim.openstreetmap.org/search?q={location}&format=json"
    headers = {"User-Agent": "healthcare-app/1.0 (your@email.com)"}
    response = requests.get(url, headers=headers)
    data = response.json()
    if data:
        lat = data[0]['lat']
        lon = data[0]['lon']
        return lat, lon
    else:
        return None, None

# ============================
# Hospital Type by Disease
# ============================
def get_hospital_type_for_disease(disease):
    mapping = {
        "heart attack": "cardiology",
        "stroke": "neurology",
        "fracture": "orthopedic",
        "diabetes": "endocrinology",
        "covid-19": "general",
        # Add more mappings as needed
    }
    return mapping.get(disease.lower(), "general")

# ============================
# Find Hospitals Within Radius
# ============================
def find_hospitals_within_radius(location, radius_km=2, limit=10):
    lat, lon = geocode_location(location)
    if not lat or not lon:
        return ["Could not geocode location."]
    radius_m = radius_km * 1000
    overpass_url = "http://overpass-api.de/api/interpreter"
    query = f"""
    [out:json][timeout:25];
    (
      node["amenity"="hospital"](around:{radius_m},{lat},{lon});
      way["amenity"="hospital"](around:{radius_m},{lat},{lon});
      relation["amenity"="hospital"](around:{radius_m},{lat},{lon});
    );
    out center {limit};
    """
    response = requests.post(overpass_url, data=query, headers={"User-Agent": "healthcare-app/1.0 (your@email.com)"})
    try:
        data = response.json()
    except Exception as e:
        st.error(f"Overpass API error: {e}")
        st.write("Raw response text:", response.text)
        return ["Error: Could not decode Overpass response."]
    hospitals = []
    for element in data.get("elements", [])[:limit]:
        name = element.get("tags", {}).get("name", "Unknown Hospital")
        lat = element.get("lat", element.get("center", {}).get("lat"))
        lon = element.get("lon", element.get("center", {}).get("lon"))
        hospitals.append(f"{name} (Lat: {lat}, Lon: {lon})")
    return hospitals

# ============================
# LangChain Tools (minimal)
# ============================
tools = [
    Tool(
        name="Symptom Classifier",
        func=lambda symptoms: classify_symptoms(symptoms),
        description="Classify symptoms into General, Critical, or Emergency"
    ),
    Tool(
        name="Disease Predictor",
        func=lambda symptoms: predict_disease(symptoms),
        description="Predict possible disease from given symptoms"
    ),
    Tool(
        name="Treatment Advisor",
        func=lambda args: get_treatment_and_advice(args["disease"], args["category"]),
        description="Suggest treatment and advice based on disease and category"
    ),
]

# ============================
# LangChain Agent Initialization
# ============================
if not OPENAI_api_key:
    st.error("OpenAI API key not found. Please set OPENAI_API_KEY in your environment.")

llm = OpenAI(temperature=0, openai_api_key=OPENAI_api_key)
agent = initialize_agent(tools, llm, agent="zero-shot-react-description", verbose=True)

# ============================
# Streamlit UI
# ============================
st.set_page_config(page_title="Healthcare Multi-Agent AI", page_icon="🩺", layout="centered")
st.title("🩺 Healthcare Multi-Agent AI Assistant (LangChain)")
st.write("This AI uses multiple specialized agents to process your symptoms and give advice.")

symptoms_input = st.multiselect("Select your symptoms", options=symptom_columns)
location_input = st.text_input("Enter your city or location")

if st.button("Run Multi-Agent System"):
    if not symptoms_input or not location_input:
        st.error("Please enter symptoms and location.")
    else:
        category = classify_symptoms(symptoms_input)
        disease = predict_disease(symptoms_input)
        advice = get_treatment_and_advice(disease, category)
        st.subheader(f"Category: {category}")
        st.write(f"*Predicted Disease:* {disease}")
        st.write(f"*Advice:* {advice}")
        hospital_type = get_hospital_type_for_disease(disease)
        hospitals = find_hospitals_within_radius(location_input, radius_km=2, limit=10)
        # Fallback to general hospital if no results
        if (not hospitals or "Error" in hospitals[0]):
            hospitals = find_hospitals_osm(location_input, hospital_type="", limit=10)
            if hospitals and "Error" not in hospitals[0]:
                st.subheader(f"Nearby hospitals for curing {disease.capitalize()} (OpenStreetMap):")
                for h in hospitals:
                    st.write(h)
            else:
                st.warning("No hospitals found for your location. Try a nearby larger city or check your spelling.")
        else:
            st.subheader(f"Nearby hospitals for curing {disease.capitalize()} (OpenStreetMap):")
            for h in hospitals:
                st.write(h)

        # Optional debug info (for development only)
        lat, lon = geocode_location(location_input)
        st.write(f"Geocoded location: lat={lat}, lon={lon}")
        hospitals_debug = find_hospitals_within_radius(location_input, radius_km=5, limit=10)
        for h in hospitals_debug:
            st.write(h)
