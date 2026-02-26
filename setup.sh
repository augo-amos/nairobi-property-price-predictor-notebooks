#!/bin/bash
# Setup script for Nairobi Property Price Predictor

echo "=========================================="
echo "Setting up Nairobi Property Price Predictor"
echo "=========================================="

# Create directories
mkdir -p data/raw data/processed models notebooks app

# Create virtual environment
echo "Creating virtual environment..."
python3 -m venv venv

# Activate virtual environment
source venv/bin/activate

# Install requirements
echo "Installing requirements..."
pip install --upgrade pip
pip install -r requirements.txt

echo ""
echo "=========================================="
echo "Setup complete!"
echo "=========================================="
echo ""
echo "Next steps:"
echo "1. Activate environment: source venv/bin/activate"
echo "2. Run notebooks in order:"
echo "   - 01_enhanced_scraper.ipynb"
echo "   - 02_data_cleaning_feature_engineering.ipynb"
echo "   - 03_model_training.ipynb"
echo "   - 04_create_streamlit_app.ipynb"
echo "3. Run the app: streamlit run app/predictor_app.py"
