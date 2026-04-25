import streamlit as st
import pandas as pd
from databricks import sql
from databricks.sdk.core import Config
from PIL import Image
import io
import base64
import json
import requests
import mlflow.sklearn
from dotenv import load_dotenv

# Load secret environment variables from the .env file
load_dotenv()

# Configure MLflow
mlflow.set_tracking_uri("databricks")

# 1. Automatic Authentication using Databricks App Context
cfg = Config()

@st.cache_resource
def get_connection(http_path):
    """Establishes a secure connection to your Databricks SQL Warehouse."""
    server_hostname = cfg.host.replace('https://', '').replace('http://', '')
    return sql.connect(
        server_hostname=server_hostname,
        http_path=http_path,
        credentials_provider=lambda: cfg.authenticate,
        _use_arrow_native_complex_types=False
    )

def extract_soil_data_from_image(image_bytes, conn):
    """
    Extracts soil health parameters from uploaded Soil Health Card image.
    Uses Databricks AI functions (ai_parse_document + ai_extract) for OCR and structured extraction.
    """
    try:
        # Encode image to base64 for SQL query
        image_b64 = base64.b64encode(image_bytes).decode('utf-8')
        
        # SQL query using ai_parse_document and ai_extract
        query = f"""
        WITH parsed_image AS (
            SELECT ai_parse_document(
                unbase64('{image_b64}'),
                MAP('version', '2.0')
            ) AS parsed_content
        )
        SELECT 
            ai_extract(
                parsed_content,
                '{{
                    "district": {{
                        "type": "string",
                        "description": "District name (e.g., Pune, Nashik, Satara)"
                    }},
                    "soil_ph": {{
                        "type": "number",
                        "description": "Soil pH value (typically between 4.0 and 9.0)"
                    }},
                    "nitrogen": {{
                        "type": "number",
                        "description": "Available Nitrogen (N) content in kg/ha"
                    }},
                    "phosphorous": {{
                        "type": "number",
                        "description": "Available Phosphorous (P) content in kg/ha"
                    }},
                    "potassium": {{
                        "type": "number",
                        "description": "Available Potassium (K) content in kg/ha"
                    }}
                }}',
                MAP(
                    'instructions', 
                    'Extract soil health parameters from an Indian Soil Health Card. Look for NPK values and pH. Values may be in different units - convert to kg/ha if needed.'
                )
            ) AS extracted_data
        FROM parsed_image
        """
        
        with conn.cursor() as cursor:
            cursor.execute(query)
            result = cursor.fetchone()
            
            if result and result[0]:
                # Parse the JSON string returned by ai_extract
                try:
                    response_dict = json.loads(result[0])
                except json.JSONDecodeError:
                    raise ValueError("Failed to parse JSON string returned by AI extraction.")
                
                # Extract fields directly from the parsed dictionary
                extracted_data = {
                    'district': response_dict.get('district', 'Pune'),
                    'soil_ph': float(response_dict.get('soil_ph', 7.0)) if response_dict.get('soil_ph') else 7.0,
                    'nitrogen': float(response_dict.get('nitrogen', 90.0)) if response_dict.get('nitrogen') else 90.0,
                    'phosphorous': float(response_dict.get('phosphorous', 40.0)) if response_dict.get('phosphorous') else 40.0,
                    'potassium': float(response_dict.get('potassium', 40.0)) if response_dict.get('potassium') else 40.0
                }
                
                st.success("✅ Data extracted successfully using AI!")
                st.info("Please verify the extracted values below and adjust if needed.")
                
                return extracted_data
            else:
                raise ValueError("No data returned from the database.")
                    
    except Exception as e:
        st.warning(f"⚠️ AI extraction failed: {str(e)}")
        st.info("📝 Please enter the values manually below.")
        
        # Return default values if extraction fails
        return {
            'district': 'Pune',
            'soil_ph': 6.5,
            'nitrogen': 90.0,
            'phosphorous': 40.0,
            'potassium': 40.0
        }

# ================================
# MLflow Configuration & Logic
# ================================
CROP_MODEL_RUN_ID = "f1519473a0e24ed1aae874def6ceb440"
PRICE_MODEL_RUN_ID = "2c4fcaed12154fc19f34bb35a223fa1b"

harvest_days = {
    "rice": 120, "maize": 100, "chickpea": 110, "pigeonpeas": 150, 
    "blackgram": 90, "lentil": 110, "kidneybeans": 95
}

DISTRICT_COORDS = {
    "Pune": (18.5204, 73.8567), "Nashik": (19.9975, 73.7898), 
    "Satara": (17.6805, 74.0183), "Solapur": (17.6599, 75.9064), 
    "Ahmednagar": (19.0952, 74.7496), "Kolhapur": (16.7050, 74.2433)
}

def get_weather(district):
    lat, lon = DISTRICT_COORDS.get(district, (18.5204, 73.8567))
    url = f"https://api.open-meteo.com/v1/forecast?latitude={lat}&longitude={lon}&current_weather=true&hourly=relativehumidity_2m"
    try:
        response = requests.get(url).json()
        temp = response['current_weather']['temperature']
        humidity = response['hourly']['relativehumidity_2m'][0]
        return temp, humidity
    except Exception:
        return 28.0, 60.0

@st.cache_resource
def load_crop_model():
    return mlflow.sklearn.load_model(f"runs:/{CROP_MODEL_RUN_ID}/crop_model")

@st.cache_resource
def load_price_models():
    models = {}
    for crop in harvest_days.keys():
        try:
            uri = f"runs:/{PRICE_MODEL_RUN_ID}/{crop}_model"
            models[crop] = mlflow.sklearn.load_model(uri)
        except Exception:
            pass
    return models

@st.cache_data
def load_timeseries():
    df = pd.read_csv("final_data.csv")
    df["date"] = pd.to_datetime(df["date"])
    df = df.sort_values(["crop", "date"])
    return df

def create_features(df):
    df = df.copy()
    df["lag_1"] = df["price"].shift(1)
    df["lag_7"] = df["price"].shift(7)
    df["lag_30"] = df["price"].shift(30)
    df["rolling_mean_7"] = df["price"].rolling(7).mean()
    df["rolling_mean_30"] = df["price"].rolling(30).mean()
    df["month"] = df["date"].dt.month
    df["day_of_week"] = df["date"].dt.dayofweek
    return df.dropna()

def forecast_price(crop, df, model, horizon_days):
    df_crop = df[df["crop"] == crop].copy().sort_values("date")
    temp_df = df_crop.copy()
    for _ in range(horizon_days):
        feat_df = create_features(temp_df)
        last_row = feat_df.iloc[-1:]
        X = last_row.drop(["price", "date", "crop"], axis=1)
        pred = model.predict(X)[0]
        new_row = {"date": temp_df["date"].iloc[-1] + pd.Timedelta(days=1), "price": pred, "crop": crop}
        temp_df = pd.concat([temp_df, pd.DataFrame([new_row])], ignore_index=True)
    return float(temp_df.iloc[-1]["price"])

def get_top_crops(input_data, model, top_k=5):
    df_input = pd.DataFrame([input_data])
    probs = model.predict_proba(df_input)[0]
    classes = model.classes_
    df_probs = pd.DataFrame({"crop": classes, "confidence_score": probs})
    df_probs = df_probs.sort_values("confidence_score", ascending=False)
    return df_probs.head(top_k)

def generate_recommendations(N, P, K, temperature, humidity, ph, rainfall):
    crop_model = load_crop_model()
    price_models = load_price_models()
    df_ts = load_timeseries()
    
    input_data = {"N": N, "P": P, "K": K, "temperature": temperature, "humidity": humidity, "ph": ph, "rainfall": rainfall}
    top_crops = get_top_crops(input_data, crop_model, top_k=5)
    
    results = []
    for _, row in top_crops.iterrows():
        crop = row["crop"]
        confidence = row["confidence_score"]
        if crop not in price_models: continue
        try:
            horizon = harvest_days[crop]
            predicted_price = forecast_price(crop, df_ts, price_models[crop], horizon)
            results.append({"crop_name": crop, "confidence_score": float(confidence), "predicted_price": predicted_price, "lifecycle_advice": f"Sow now. Expected harvest in {horizon} days."})
        except Exception:
            pass
            
    if not results:
        return pd.DataFrame()
        
    df_results = pd.DataFrame(results)
    df_results["score"] = df_results["confidence_score"] * df_results["predicted_price"]
    df_results = df_results.sort_values("score", ascending=False)
    return df_results[["crop_name", "confidence_score", "predicted_price", "lifecycle_advice"]]

# 2. Build the Streamlit UI
st.title("🌱 Krishi-Sahayak: AI Crop Advisory")
st.markdown("**Powered by ML, Real-time Weather & Historical Rainfall Data**")

# SQL Warehouse Configuration
http_path = st.text_input(
    "SQL Warehouse HTTP Path:", 
    placeholder="/sql/1.0/warehouses/60e9bad79dd8692f",
    help="Find this in Databricks → SQL Warehouses → Connection Details"
)

st.divider()

# Input Method Selection
st.subheader("📋 Enter Soil Details")
input_method = st.radio(
    "Choose input method:",
    ["Manual Entry", "Upload Soil Health Card"],
    horizontal=True
)

# Initialize session state for form values
if 'soil_data' not in st.session_state:
    st.session_state.soil_data = {
        'district': 'Pune',
        'soil_ph': 6.5,
        'nitrogen': 90.0,
        'phosphorous': 40.0,
        'potassium': 40.0
    }

# Image Upload Method
if input_method == "Upload Soil Health Card":
    st.markdown("### 📸 Upload Soil Health Card")
    st.info("💡 The AI will automatically extract NPK values and pH from your Soil Health Card")
    
    uploaded_file = st.file_uploader(
        "Upload a clear image of your Soil Health Card",
        type=['png', 'jpg', 'jpeg'],
        help="Supported formats: PNG, JPG, JPEG"
    )
    
    if uploaded_file is not None:
        # Display uploaded image
        image = Image.open(uploaded_file)
        col_img1, col_img2, col_img3 = st.columns([1, 2, 1])
        with col_img2:
            st.image(image, caption="Uploaded Soil Health Card", use_container_width=True)
        
        # Extract data from image using AI
        if http_path:
            with st.spinner("🔍 Extracting data using AI..."):
                try:
                    conn = get_connection(http_path)
                    image_bytes = uploaded_file.getvalue()
                    extracted_data = extract_soil_data_from_image(image_bytes, conn)
                    
                    # Update session state with extracted data
                    st.session_state.soil_data.update(extracted_data)
                    
                except Exception as e:
                    st.error(f"❌ Error during extraction: {e}")
                    st.info("📝 Please enter values manually below.")
        else:
            st.warning("⚠️ Please provide SQL Warehouse HTTP Path to enable AI extraction")

# Display Input Form (either pre-filled from image or for manual entry)
st.markdown("### 🌾 Farm Details")

col1, col2 = st.columns(2)
with col1:
    district = st.selectbox(
        "District",
        ["Pune", "Nashik", "Satara", "Solapur", "Ahmednagar", "Kolhapur"],
        index=["Pune", "Nashik", "Satara", "Solapur", "Ahmednagar", "Kolhapur"].index(
            st.session_state.soil_data['district']
        ) if st.session_state.soil_data['district'] in ["Pune", "Nashik", "Satara", "Solapur", "Ahmednagar", "Kolhapur"] else 0
    )
    
    soil_ph = st.number_input(
        "Soil pH",
        min_value=3.0,
        max_value=11.0,
        value=float(st.session_state.soil_data['soil_ph']),
        step=0.1,
        help="Typical range: 5.5 - 8.5"
    )

with col2:
    nitrogen = st.number_input(
        "Nitrogen (N) - kg/ha",
        min_value=0.0,
        max_value=200.0,
        value=float(st.session_state.soil_data['nitrogen']),
        step=5.0,
        help="Available Nitrogen content"
    )
    
    phosphorous = st.number_input(
        "Phosphorous (P) - kg/ha",
        min_value=0.0,
        max_value=200.0,
        value=float(st.session_state.soil_data['phosphorous']),
        step=5.0,
        help="Available Phosphorous content"
    )

col3, col4 = st.columns(2)

with col3:
    potassium = st.number_input(
        "Potassium (K) - kg/ha",
        min_value=0.0,
        max_value=200.0,
        value=float(st.session_state.soil_data['potassium']),
        step=5.0,
        help="Available Potassium content"
    )

with col4:
    rainfall = st.number_input(
        "Rainfall (mm)",
        min_value=0.0,
        max_value=3000.0,
        value=150.0,
        step=10.0,
        help="Expected seasonal rainfall"
    )

st.divider()

# Generate Advisory Button
if st.button("🌾 Generate Crop Recommendations", type="primary", use_container_width=True):
    with st.spinner("🔍 Fetching weather and analyzing data using MLflow models..."):
        try:
            # 1. Fetch Real-time Weather
            temp, humidity = get_weather(district)
            
            # 2. Run ML models for Recommendations
            results_df = generate_recommendations(
                nitrogen, phosphorous, potassium, temp, humidity, soil_ph, rainfall
            )
            
            if not results_df.empty:
                st.success("✅ Recommendations Generated Successfully!")
                
                # Display comprehensive summary
                with st.expander("📊 Analysis Summary", expanded=True):
                    col_a, col_b, col_c = st.columns(3)
                    with col_a:
                        st.metric("📍 District", district)
                        st.metric("🌡️ Temperature", f"{temp:.1f}°C")
                    with col_b:
                        st.metric("🌧️ Rainfall", f"{rainfall:.0f} mm")
                        st.metric("💧 Humidity", f"{humidity:.0f}%")
                    with col_c:
                        st.metric("🧪 Soil pH", f"{soil_ph:.1f}")
                        st.metric("🌱 N-P-K", f"{nitrogen:.0f}-{phosphorous:.0f}-{potassium:.0f}")
                
                st.info("💡 **How it works**: Our MLflow model predicts crops based on soil and real-time weather, then forecasts market prices at harvest time.")
                
                # Display top recommendations
                st.subheader("🏆 Top Recommended Crops")
                
                # Show top 5 crops as cards
                for idx, row in results_df.head(5).iterrows():
                    confidence_pct = row['confidence_score'] * 100
                    
                    with st.expander(
                        f"{'🥇' if idx==0 else '🥈' if idx==1 else '🥉' if idx==2 else '🌾'} "
                        f"{row['crop_name'].title()} - "
                        f"₹{row['predicted_price']:.0f}/quintal "
                        f"({confidence_pct:.1f}% match)",
                        expanded=(idx==0)
                    ):
                        st.markdown(f"**Confidence Score:** {confidence_pct:.1f}%")
                        st.markdown(f"**Expected Market Price:** ₹{row['predicted_price']:.2f}/quintal")
                        st.markdown("**Cultivation Guide:**")
                        st.info(row['lifecycle_advice'])
                
                # Display full table
                with st.expander("📋 View All Recommendations"):
                    display_df = results_df[['crop_name', 'confidence_score', 'predicted_price']].copy()
                    display_df['confidence_score'] = display_df['confidence_score'] * 100
                    display_df.columns = ['Crop', 'Match (%)', 'Price (₹/quintal)']
                    st.dataframe(display_df, use_container_width=True)
                    
            else:
                st.error("❌ No recommendations found for this combination.")
                st.info("💡 Try adjusting your soil parameters.")
                
        except Exception as e:
            st.error(f"❌ Error: {e}")
            st.info("""
            **Troubleshooting:**
            1. Ensure the Databricks Environment Variables are properly set in .env
            2. Ensure `final_data.csv` is in the correct directory.
            """)

# Footer
st.divider()
st.markdown("---")
st.markdown(
    """
    <div style='text-align: center; color: gray;'>
    <small>
    🌱 Krishi-Sahayak | Powered by Databricks Lakehouse AI<br>
    ML Model + Real-time Weather + Historical Rainfall Data
    </small>
    </div>
    """,
    unsafe_allow_html=True
)
