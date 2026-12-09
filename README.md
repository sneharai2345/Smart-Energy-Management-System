# Smart Energy Management System

## About the Project:
Smart Energy Management System is a Python-based application that analyzes electricity consumption, predicts future energy usage using Machine Learning, and estimates carbon emissions.

The project uses an interactive Streamlit dashboard to display energy consumption data, prediction results, electricity costs, and carbon footprint information.

## Objectives:
- To analyze electricity consumption patterns.
- To predict future energy usage using Machine Learning.
- To calculate estimated carbon emissions.
- To compare the performance of different ML models.
- To estimate electricity costs and carbon footprint.

## Technologies Used:
- Python
- Pandas and NumPy
- Scikit-learn
- SQLite
- Streamlit
- Plotly
- Joblib
- Git and GitHub

## Machine Learning Models:
The project uses two regression algorithms:

1. Linear Regression
2. Random Forest Regression

### Model Performance:
The models are evaluated using MAE, RMSE, and MAPE.

| Model | MAE | RMSE | MAPE |
|---|---:|---:|---:|
| Improved Linear Regression | 2.6455 | 4.3130 | 8.4661% |
| Improved Random Forest | 2.3767 | 4.3678 | 7.5238% |

## Features:
- User login and registration
- Energy consumption dashboard
- Energy analysis
- Carbon emission analysis
- Energy prediction using Machine Learning
- Electricity cost calculator
- Carbon footprint calculator
- Downloadable CSV reports

## Installation and Setup:

### 1. Clone the repository:
```bash
git clone https://github.com/sneharai2345/Smart-Energy-Management-System.git
```

### 2. Open the project folder:
```bash
cd Smart-Energy-Management-System
```

### 3. Create a virtual environment:
```bash
python -m venv .venv
```

### 4. Activate the environment (Windows):
```powershell
.\.venv\Scripts\Activate.ps1
```

### 5. Install the required libraries:
```bash
pip install streamlit pandas numpy scikit-learn plotly joblib
```

### 6. Train the Machine Learning models:
```bash
python .\energy_dataset\train_improved_models.py
```

This generates the trained model file required to run the application.

Note: The dataset `data/iiit_delhi/academic_building_hourly.csv` must be available before running the training script.

### 7. Run the application:
```bash
python -m streamlit run app.py
```

## Future Scope:
- Real-time energy monitoring
- Improving prediction accuracy
- Renewable energy integration
- Cloud deployment

## Project Details:
- Project Title: Smart Energy Consumption Forecasting and Carbon Footprint Analysis System
- Domain: Artificial Intelligence, Machine Learning and Data Science
- Application Area: Environment and Energy Management