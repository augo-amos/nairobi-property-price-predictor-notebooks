
# Nairobi Property Price Predictor

A machine learning web application that predicts property prices in Nairobi, Kenya based on location, size, bedrooms, and other features.

![Python](https://img.shields.io/badge/Python-3.9-blue)
![Streamlit](https://img.shields.io/badge/Streamlit-1.25-red)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.3-orange)
![License](https://img.shields.io/badge/License-MIT-green)

## Overview

This project is a complete prop-tech MVP that:
- Scrapes real property data from Kenyan real estate websites
- Cleans and processes the data to handle missing values and inconsistencies
- Trains multiple machine learning models (Linear Regression, Random Forest, Gradient Boosting)
- Provides an interactive web app for price prediction
- Offers market insights through interactive visualizations

## Features

### Price Prediction
- Estimate property values based on:
  - Location (neighborhood in Nairobi)
  - Number of bedrooms and bathrooms
  - Property size in square meters
  - Property type (Apartment, House, Townhouse, etc.)
- Get price range with model accuracy (±MAE)
- View comparable properties

### Market Insights
- **Location Analysis**: Compare median prices across Nairobi neighborhoods
- **Price Trends**: View price distribution and trends
- **Size Impact**: Analyze relationship between size and price
- **Property Types**: Compare prices by property type

### Model Performance
- Multiple models compared (Linear Regression, Ridge, Random Forest, Gradient Boosting)
- Best model selected based on Mean Absolute Error (MAE)
- Feature importance analysis
- Cross-validation for robustness

## Tech Stack

| Component | Technology |
|-----------|------------|
| Language | Python 3.9+ |
| Data Processing | Pandas, NumPy |
| Machine Learning | Scikit-learn, XGBoost |
| Web Framework | Streamlit |
| Visualization | Plotly, Matplotlib, Seaborn |
| Web Scraping | BeautifulSoup, Requests, Playwright |
| Development | Jupyter Notebooks |
| Deployment | Streamlit Cloud |

## Project Structure

```
nairobi-proptech/
├── data/
│   ├── raw/                    # Raw scraped data
│   └── processed/              # Cleaned and feature-engineered data
├── models/                      # Trained model files
│   ├── final_model.pkl
│   ├── scaler.pkl
│   ├── location_encoder.pkl
│   ├── property_encoder.pkl
│   ├── feature_names.pkl
│   └── model_metadata.csv
├── notebooks/                   # Jupyter notebooks
│   ├── 01_enhanced_scraper.ipynb
│   ├── 02_data_cleaning_feature_engineering.ipynb
│   ├── 03_model_training.ipynb
│   └── 04_create_streamlit_app.ipynb
├── app/                         # Streamlit web application
│   └── predictor_app.py
├── requirements.txt             # Python dependencies
├── setup.sh                     # Setup script
├── .gitignore                   # Git ignore file
└── README.md                    # Project documentation
```

## Quick Start

### Prerequisites
- Python 3.9 or higher
- Git
- (Optional) Playwright for web scraping

### Installation

1. **Clone the repository**
   ```bash
   git clone https://github.com/yourusername/nairobi-proptech.git
   cd nairobi-proptech
   ```

2. **Run setup script**
   ```bash
   chmod +x setup.sh
   ./setup.sh
   ```

   Or manually:
   ```bash
   # Create virtual environment
   python -m venv venv
   source venv/bin/activate  # Windows: venv\Scripts\activate

   # Install requirements
   pip install -r requirements.txt
   ```

3. **Run the notebooks in order**
   ```bash
   jupyter notebook
   ```
   Open and run:
   - `01_enhanced_scraper.ipynb` - Scrape property data
   - `02_data_cleaning_feature_engineering.ipynb` - Clean and prepare data
   - `03_model_training.ipynb` - Train and evaluate models
   - `04_create_streamlit_app.ipynb` - Create the web app

4. **Launch the web app**
   ```bash
   streamlit run app/predictor_app.py
   ```

## Model Training

The model training process:
1. **Data Preparation**: Handle missing values, encode categorical variables
2. **Feature Selection**: Test multiple feature combinations
3. **Model Comparison**: Compare Linear Regression, Ridge, Random Forest, Gradient Boosting
4. **Hyperparameter Tuning**: Grid search for best parameters
5. **Evaluation**: MAE, RMSE, R², cross-validation

### Sample Results
| Model | MAE (KES) | R² | Features |
|-------|-----------|-----|----------|
| Random Forest | ±2,500,000 | 0.85 | Location, Bedrooms, Size |
| Gradient Boosting | ±2,800,000 | 0.82 | Location, Bedrooms |
| Linear Regression | ±3,200,000 | 0.78 | Location only |

## Deployment

### Deploy on Streamlit Cloud (Free)

1. **Push code to GitHub**
   ```bash
   git add .
   git commit -m "Ready for deployment"
   git push
   ```

2. **Go to Streamlit Cloud**
   - Visit [share.streamlit.io](https://share.streamlit.io)
   - Sign in with GitHub

3. **Deploy your app**
   - Click "New app"
   - Select your repository
   - Branch: `main`
   - Main file path: `app/predictor_app.py`
   - Click "Deploy"

4. **Access your app**
   - URL: `https://augo-amos-nairobi-proptech-app-predictor-app.streamlit.app`

### Alternative: Deploy on Heroku

1. Create `Procfile`:
   ```
   web: streamlit run app/predictor_app.py --server.port $PORT
   ```

2. Deploy:
   ```bash
   heroku create your-app-name
   git push heroku main
   ```

## Usage Examples

### Example 1: Apartment in Kilimani
- **Location**: Kilimani
- **Type**: Apartment
- **Bedrooms**: 2
- **Bathrooms**: 2
- **Size**: 85 sqm
- **Predicted Price**: KES 12,500,000 ± 2,500,000

### Example 2: House in Karen
- **Location**: Karen
- **Type**: House
- **Bedrooms**: 4
- **Bathrooms**: 3
- **Size**: 250 sqm
- **Predicted Price**: KES 45,000,000 ± 2,500,000

## Contributing

Contributions are welcome! Please:

1. Fork the repository
2. Create a feature branch (`git checkout -b feature/AmazingFeature`)
3. Commit changes (`git commit -m 'Add AmazingFeature'`)
4. Push to branch (`git push origin feature/AmazingFeature`)
5. Open a Pull Request

## License

MIT License - feel free to use this project for learning or commercial purposes.

## Acknowledgments

- Data sourced from:
  - [BuyRentKenya](https://www.buyrentkenya.com)
  - [Jiji](https://jiji.co.ke)
  - [Property24](https://www.property24.co.ke)
  - [PigiaMe](https://www.pigiame.co.ke)
- Built as part of a 6-day prop-tech MVP sprint
- Inspired by real-world property price prediction needs in Nairobi

## Contact

Your Name - [augoamos@gmail.com](mailto:augoamos@gmail.com)

Project Link: [https://github.com/augo-amos/nairobi-proptech](https://github.com/augo-amos/nairobi-proptech)

## Future Improvements

- [ ] Add more data sources
- [ ] Includeamenities in prediction
- [ ] Add time-based trends
- [ ] Mobile app version
- [ ] API endpoint for predictions
- [ ] More detailed location mapping
- [ ] Rental yield calculator
- [ ] Price trend forecasts

---

**Star this repo if you find it useful!**
```
