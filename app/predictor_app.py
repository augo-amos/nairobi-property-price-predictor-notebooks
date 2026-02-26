"""
Nairobi Property Price Predictor
A machine learning web app for estimating property prices in Nairobi
"""

import streamlit as st
import pandas as pd
import numpy as np
import joblib
import plotly.express as px
import plotly.graph_objects as go
from datetime import datetime
import os

# Page configuration
st.set_page_config(
    page_title="Nairobi Property Price Predictor",
    page_icon="🏠",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
<style>
    .main-header {
        font-size: 2.5rem;
        color: #1E88E5;
        text-align: center;
        margin-bottom: 0;
    }
    .sub-header {
        font-size: 1.2rem;
        color: #424242;
        text-align: center;
        margin-top: 0;
        margin-bottom: 2rem;
    }
    .prediction-box {
        background-color: #f0f2f6;
        padding: 2rem;
        border-radius: 10px;
        text-align: center;
        border-left: 5px solid #1E88E5;
        margin: 1rem 0;
    }
    .prediction-price {
        font-size: 3rem;
        color: #1E88E5;
        font-weight: bold;
    }
    .prediction-range {
        font-size: 1.2rem;
        color: #424242;
    }
    .metric-card {
        background-color: white;
        padding: 1rem;
        border-radius: 5px;
        box-shadow: 0 2px 4px rgba(0,0,0,0.1);
        text-align: center;
        margin: 0.5rem 0;
    }
    .stButton > button {
        background-color: #1E88E5;
        color: white;
        font-weight: bold;
        width: 100%;
    }
    .stButton > button:hover {
        background-color: #1565C0;
    }
</style>
""", unsafe_allow_html=True)

# Title
st.markdown('<p class="main-header">🏠 Nairobi Property Price Predictor</p>', unsafe_allow_html=True)
st.markdown('<p class="sub-header">Estimate property values in Nairobi using machine learning</p>', unsafe_allow_html=True)

# Load data and models
@st.cache_data
def load_data():
    """Load the cleaned dataset"""
    try:
        df = pd.read_csv('data/processed/clean_listings.csv')
        return df
    except FileNotFoundError:
        st.error("Data file not found. Please run the previous notebooks first.")
        return None

@st.cache_resource
def load_models():
    """Load trained model and artifacts"""
    try:
        model = joblib.load('models/final_model.pkl')
        scaler = joblib.load('models/scaler.pkl')
        location_encoder = joblib.load('models/location_encoder.pkl')
        property_encoder = joblib.load('models/property_encoder.pkl')
        feature_names = joblib.load('models/feature_names.pkl')
        metadata = pd.read_csv('models/model_metadata.csv', index_col=0).squeeze().to_dict()
        return model, scaler, location_encoder, property_encoder, feature_names, metadata
    except Exception as e:
        st.error(f"Error loading models: {str(e)}")
        return None, None, None, None, None, None

# Load data
df = load_data()

# Load models
model, scaler, location_encoder, property_encoder, feature_names, metadata = load_models()

# Check if data loaded successfully
if df is None:
    st.stop()

# Check if models loaded successfully
if model is None:
    st.warning("Models not found. Please run the training notebook first.")
    st.info("Run Notebook 3: Model Training and Evaluation to create the models.")
    
    # Show option to use sample data for demo
    if st.button("Use Sample Data for Demo"):
        # Create sample data for demonstration
        st.info("Creating sample data for demo purposes...")
        # Sample locations
        locations = ['Kilimani', 'Kileleshwa', 'Westlands', 'Karen', 'Lavington', 
                    'Runda', 'Langata', 'South C', 'Parklands', 'Eastlands']
        property_types = ['Apartment', 'House', 'Townhouse', 'Villa']
        
        # Generate sample data
        np.random.seed(42)
        n_samples = 100
        sample_df = pd.DataFrame({
            'location': np.random.choice(locations, n_samples),
            'property_type': np.random.choice(property_types, n_samples),
            'bedrooms': np.random.randint(1, 6, n_samples),
            'bathrooms': np.random.randint(1, 5, n_samples),
            'size_sqm': np.random.randint(50, 300, n_samples),
            'price': np.random.randint(5000000, 50000000, n_samples),
            'price_per_sqm': np.random.randint(50000, 200000, n_samples),
            'scraped_at': datetime.now().strftime('%Y-%m-%d')
        })
        df = sample_df
        st.success("Sample data loaded successfully!")
    else:
        st.stop()

# Sidebar for inputs
with st.sidebar:
    st.image("https://img.icons8.com/color/96/000000/real-estate.png", width=80)
    st.title("Property Details")
    st.markdown("---")
    
    # Location selection
    locations = sorted(df['location'].unique())
    location = st.selectbox(
        " Location",
        options=locations,
        help="Select the neighborhood in Nairobi"
    )
    
    # Property type
    property_types = sorted(df['property_type'].unique())
    property_type = st.selectbox(
        "🏢 Property Type",
        options=property_types,
        help="Type of property"
    )
    
    # Bedrooms
    bedrooms = st.number_input(
        "🛏️ Bedrooms",
        min_value=1,
        max_value=10,
        value=3,
        help="Number of bedrooms"
    )
    
    # Bathrooms
    bathrooms = st.number_input(
        "🚿 Bathrooms",
        min_value=1.0,
        max_value=8.0,
        value=2.0,
        step=0.5,
        help="Number of bathrooms"
    )
    
    # Size (if available in features)
    if model is not None and 'size_sqm' in feature_names:
        size_sqm = st.number_input(
            "📏 Size (sqm)",
            min_value=20,
            max_value=1000,
            value=120,
            step=10,
            help="Property size in square meters"
        )
    else:
        size_sqm = None
        if model is not None:
            st.info("Size not used in current model")
    
    st.markdown("---")
    
    # Model info
    if model is not None:
        st.success("✅ Model loaded")
        st.info(f"📊 Model: {metadata.get('model_type', 'Unknown')}")
        st.info(f"🎯 MAE: KES {float(metadata.get('mae', 0)):,.0f}")
    
    predict_button = st.button("🔮 Predict Price", type="primary", use_container_width=True)

# Main content area
col1, col2 = st.columns([2, 1])

with col1:
    if predict_button and model is not None:
        try:
            # Prepare input data
            input_data = {}
            
            # Encode location
            input_data['location_encoded'] = location_encoder.transform([location])[0]
            
            # Encode property type if needed
            if 'property_type_encoded' in feature_names:
                input_data['property_type_encoded'] = property_encoder.transform([property_type])[0]
            
            # Add numeric features
            input_data['bedrooms'] = bedrooms
            input_data['bathrooms'] = bathrooms
            if 'size_sqm' in feature_names and size_sqm:
                input_data['size_sqm'] = size_sqm
            
            # Create DataFrame with correct feature order
            input_df = pd.DataFrame([input_data])
            input_df = input_df[feature_names]  # Ensure correct order
            
            # Scale features
            input_scaled = scaler.transform(input_df)
            
            # Make prediction
            pred_log = model.predict(input_scaled)[0]
            prediction = np.exp(pred_log)
            
            # Get MAE for range
            mae = float(metadata.get('mae', 0))
            
            # Display prediction
            st.markdown('<div class="prediction-box">', unsafe_allow_html=True)
            st.markdown('<p style="font-size:1.2rem; margin-bottom:0;">Estimated Property Value</p>', unsafe_allow_html=True)
            st.markdown(f'<p class="prediction-price">KES {prediction:,.0f}</p>', unsafe_allow_html=True)
            st.markdown(f'<p class="prediction-range">📊 Price Range: KES {prediction - mae:,.0f} - KES {prediction + mae:,.0f}</p>', unsafe_allow_html=True)
            st.markdown(f'<p style="color:#666;">*Model accuracy: ±KES {mae:,.0f}</p>', unsafe_allow_html=True)
            st.markdown('</div>', unsafe_allow_html=True)
            
            # Show comparable properties
            st.subheader("🏘️ Comparable Properties")
            
            # Find similar properties
            similar = df[
                (df['location'] == location) &
                (abs(df['bedrooms'] - bedrooms) <= 1) &
                (abs(df['price'] - prediction) / prediction <= 0.3)
            ].head(5)
            
            if len(similar) > 0:
                for _, prop in similar.iterrows():
                    col_a, col_b, col_c = st.columns(3)
                    with col_a:
                        st.write(f"**{prop['location']}**")
                    with col_b:
                        st.write(f"{prop['bedrooms']} bed, {prop['bathrooms']} bath")
                    with col_c:
                        st.write(f"KES {prop['price']:,.0f}")
            else:
                st.info("No comparable properties found")
                
        except Exception as e:
            st.error(f"Error making prediction: {str(e)}")
    
    # Show market insights
    st.markdown("---")
    st.header("📊 Market Insights")
    
    # Create tabs for different insights
    tab1, tab2, tab3 = st.tabs(["📍 Location Analysis", "📈 Price Trends", "📐 Size Impact"])
    
    with tab1:
        # Average price by location
        loc_prices = df.groupby('location')['price'].agg(['mean', 'median', 'count']).sort_values('median', ascending=False).head(10)
        
        if len(loc_prices) > 0:
            fig = px.bar(
                x=loc_prices.index,
                y=loc_prices['median']/1e6,
                title="Median Price by Location (Top 10)",
                labels={'x': 'Location', 'y': 'Median Price (Millions KES)'},
                color=loc_prices['median']/1e6,
                color_continuous_scale='blues'
            )
            fig.update_layout(xaxis_tickangle=-45)
            st.plotly_chart(fig, use_container_width=True)
            
            # Show as table
            st.subheader("Price Statistics by Location")
            loc_display = loc_prices.copy()
            loc_display['mean'] = loc_display['mean'].apply(lambda x: f'KES {x:,.0f}')
            loc_display['median'] = loc_display['median'].apply(lambda x: f'KES {x:,.0f}')
            st.dataframe(loc_display, use_container_width=True)
    
    with tab2:
        # Price distribution
        fig = px.histogram(
            df, 
            x=df['price']/1e6,
            nbins=50,
            title="Price Distribution",
            labels={'x': 'Price (Millions KES)', 'y': 'Count'},
            color_discrete_sequence=['#1E88E5']
        )
        fig.add_vline(x=df['price'].median()/1e6, line_dash="dash", line_color="red", 
                     annotation_text=f"Median: {df['price'].median()/1e6:.1f}M")
        st.plotly_chart(fig, use_container_width=True)
        
        # Price by property type
        type_prices = df.groupby('property_type')['price'].median().sort_values(ascending=False)
        if len(type_prices) > 0:
            fig = px.bar(
                x=type_prices.values/1e6,
                y=type_prices.index,
                orientation='h',
                title="Median Price by Property Type",
                labels={'x': 'Median Price (Millions KES)', 'y': 'Property Type'},
                color=type_prices.values/1e6,
                color_continuous_scale='blues'
            )
            st.plotly_chart(fig, use_container_width=True)
    
    with tab3:
        # Price vs Size scatter
        if 'size_sqm' in df.columns:
            df_size = df[df['size_sqm'].notna()]
            if len(df_size) > 0:
                fig = px.scatter(
                    df_size,
                    x='size_sqm',
                    y=df_size['price']/1e6,
                    color='location',
                    hover_data=['bedrooms', 'bathrooms'],
                    title="Price vs Size",
                    labels={'size_sqm': 'Size (sqm)', 'y': 'Price (Millions KES)'}
                )
                
                # Add trend line
                if len(df_size) > 1:
                    z = np.polyfit(df_size['size_sqm'], df_size['price']/1e6, 1)
                    p = np.poly1d(z)
                    fig.add_trace(
                        go.Scatter(
                            x=df_size['size_sqm'].sort_values(),
                            y=p(df_size['size_sqm'].sort_values()),
                            mode='lines',
                            name='Trend',
                            line=dict(color='red', dash='dash')
                        )
                    )
                
                st.plotly_chart(fig, use_container_width=True)
            
            # Price per sqm by location
            if 'price_per_sqm' in df.columns:
                df_psqm = df[df['price_per_sqm'].notna()]
                if len(df_psqm) > 0:
                    loc_psqm = df_psqm.groupby('location')['price_per_sqm'].median().sort_values(ascending=False).head(10)
                    if len(loc_psqm) > 0:
                        fig = px.bar(
                            x=loc_psqm.index,
                            y=loc_psqm.values,
                            title="Price per SQM by Location (Top 10)",
                            labels={'x': 'Location', 'y': 'Price per SQM (KES)'},
                            color=loc_psqm.values,
                            color_continuous_scale='greens'
                        )
                        fig.update_layout(xaxis_tickangle=-45)
                        st.plotly_chart(fig, use_container_width=True)

with col2:
    st.header("📋 Property Statistics")
    
    # Quick stats
    st.markdown('<div class="metric-card">', unsafe_allow_html=True)
    st.metric("Total Listings", f"{len(df):,}")
    st.markdown('</div>', unsafe_allow_html=True)
    
    st.markdown('<div class="metric-card">', unsafe_allow_html=True)
    st.metric("Average Price", f"KES {df['price'].mean():,.0f}")
    st.markdown('</div>', unsafe_allow_html=True)
    
    st.markdown('<div class="metric-card">', unsafe_allow_html=True)
    st.metric("Median Price", f"KES {df['price'].median():,.0f}")
    st.markdown('</div>', unsafe_allow_html=True)
    
    st.markdown('<div class="metric-card">', unsafe_allow_html=True)
    st.metric("Price Range", f"KES {df['price'].min():,.0f} - {df['price'].max():,.0f}")
    st.markdown('</div>', unsafe_allow_html=True)
    
    # Property type distribution
    st.subheader("Property Types")
    type_counts = df['property_type'].value_counts()
    if len(type_counts) > 0:
        fig = px.pie(
            values=type_counts.values,
            names=type_counts.index,
            title="Distribution by Type"
        )
        st.plotly_chart(fig, use_container_width=True)
    
    # Bedrooms distribution
    st.subheader("Bedrooms Distribution")
    bed_counts = df['bedrooms'].value_counts().sort_index()
    if len(bed_counts) > 0:
        fig = px.bar(
            x=bed_counts.index,
            y=bed_counts.values,
            title="Properties by Bedroom Count",
            labels={'x': 'Bedrooms', 'y': 'Count'},
            color=bed_counts.values,
            color_continuous_scale='blues'
        )
        st.plotly_chart(fig, use_container_width=True)

# Footer
st.markdown("---")
col1, col2, col3, col4 = st.columns(4)
with col1:
    if model is not None:
        st.markdown(f"**Model:** {metadata.get('model_type', 'Unknown')}")
with col2:
    if model is not None:
        st.markdown(f"**MAE:** KES {float(metadata.get('mae', 0)):,.0f}")
with col3:
    if model is not None:
        st.markdown(f"**R²:** {float(metadata.get('r2', 0)):.3f}")
with col4:
    st.markdown(f"**Data:** {len(df)} properties")

st.markdown("---")
st.caption("© 2024 Nairobi Property Price Predictor | Data sourced from Kenyan real estate websites")
