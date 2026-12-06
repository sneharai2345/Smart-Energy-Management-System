
import streamlit as st
import pandas as pd
import plotly.express as px
from pathlib import Path
import joblib
import numpy as np
from auth import (
    create_database,
    register_user,
    login_user,
    reset_password,
    
)
create_database()

# ---------------- PAGE CONFIGURATION ----------------

st.set_page_config(
    page_title="Smart Energy Dashboard",
    page_icon="⚡",
    layout="wide"
)

# -------------------------------
# USER AUTHENTICATION
# -------------------------------

if "logged_in" not in st.session_state:
    st.session_state.logged_in = False

if not st.session_state.logged_in:

    st.title("Smart Energy Management System")

    st.write("Welcome! Please register or log in to continue.")

    login_tab, register_tab = st.tabs(["Login", "Register"])

    # LOGIN PAGE
    with login_tab:

        st.subheader("User Login")

        with st.form("login_form"):

            username = st.text_input("Username")
            password = st.text_input(
                "Password",
                type="password"
            )

            login_button = st.form_submit_button("Login")

        if login_button:

            if login_user(username, password):

                st.session_state.logged_in = True
                st.session_state.username = username.strip()

                st.success("Login successful!")
                st.rerun()

            else:
                st.error("Invalid username or password.")
        st.divider()

        with st.expander("🔑 Forgot Password?"):

            st.subheader("Reset Your Password")

            with st.form("forgot_password_form"):

                reset_username = st.text_input(
                    "Enter Username",
                    key="reset_username"
                )

                recovery_code = st.text_input(
                    "Enter Recovery Code",
                    key="recovery_code"
                )

                new_password = st.text_input(
                    "Enter New Password",
                    type="password",
                    key="reset_new_password"
                )

                confirm_new_password = st.text_input(
                    "Confirm New Password",
                    type="password",
                    key="reset_confirm_password"
                )

                reset_button = st.form_submit_button(
                    "Reset Password"
                )

            if reset_button:

                if new_password != confirm_new_password:
                    st.error("Passwords do not match.")

                elif not reset_username.strip() or not recovery_code.strip():
                    st.error("Please enter your username and recovery code.")

                else:
                    success, message = reset_password(
                        reset_username,
                        recovery_code,
                        new_password
                    )

                    if success:
                        st.success(message)
                    else:
                        st.error(message)

    # REGISTRATION PAGE
    with register_tab:

        st.subheader("Create New Account")

        with st.form("register_form"):

            new_username = st.text_input("Choose Username")

            new_password = st.text_input(
                "Choose Password",
                type="password"
            )

            confirm_password = st.text_input(
                "Confirm Password",
                type="password"
            )

            register_button = st.form_submit_button("Register")

        if register_button:

            if new_password != confirm_password:
                st.error("Passwords do not match.")

            else:
                success, message, recovery_code = register_user(
                    new_username,
                    new_password
                )

                if success:
                    st.success(message)

                    st.warning(
                        "Save your recovery code safely. "
                        "You will need it if you forget your password."
                    )

                    st.code(recovery_code)

                    st.download_button(
                        label="📥 Download Recovery Code",
                        data=(
                            f"Username: {new_username}\n"
                            f"Recovery Code: {recovery_code}"
                        ),
                        file_name="My_Recovery_Code.txt",
                        mime="text/plain"
                    )

                else:
                    st.error(message)

    st.stop()

# -------------------------------
# HOME PAGE
# -------------------------------

if "page" not in st.session_state:
    st.session_state.page = "Home"


st.sidebar.write(
    f"Welcome, {st.session_state.username}"
)

if st.sidebar.button("Home"):
    st.session_state.page = "Home"
    st.rerun()

if st.sidebar.button("Dashboard"):
    st.session_state.page = "Dashboard"
    st.rerun()

if st.sidebar.button("Logout"):
    st.session_state.logged_in = False
    st.session_state.page = "Home"
    st.rerun()


if st.session_state.page == "Home":

    st.title("Smart Energy Management System")

    st.subheader(
        f"Welcome, {st.session_state.username}!"
    )

    st.write(
        "Monitor electricity consumption, forecast "
        "energy usage, and analyze carbon emissions."
    )

    st.markdown("### Project Features")

    col1, col2, col3 = st.columns(3)

    col1.metric("Energy Analysis", "Available")
    col2.metric("Energy Prediction", "Available")
    col3.metric("Carbon Analysis", "Available")

    st.write(
        "Use the dashboard to explore energy data, "
        "machine learning predictions, and carbon footprint."
    )

    if st.button("Open Dashboard"):
        st.session_state.page = "Dashboard"
        st.rerun()


# ---------------- FILE PATHS ----------------

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data" / "iiit_delhi"
RESULT_DIR = BASE_DIR / "results"

# ---------------- LOAD DATA ----------------
@st.cache_data
def load_data():

    hourly = pd.read_csv(
        DATA_DIR / "academic_building_hourly.csv"
    )

    daily = pd.read_csv(
        DATA_DIR / "academic_building_daily_carbon.csv"
    )

    monthly = pd.read_csv(
        DATA_DIR / "academic_building_monthly_carbon.csv"
    )

    models = pd.read_csv(
        RESULT_DIR / "improved_model_comparison.csv"
    )

    # Convert date columns
    hourly["timestamp"] = pd.to_datetime(
        hourly["timestamp"]
    )

    daily["date"] = pd.to_datetime(
        daily["date"]
    )

    monthly["month"] = pd.to_datetime(
        monthly["month"]
    )

    return hourly, daily, monthly, models


# Load dashboard data
try:
    hourly, daily, monthly, models = load_data()

except FileNotFoundError as error:
    st.error(f"Required data file not found: {error}")
    st.stop()
    # ---------------- LOAD TRAINED MODELS ----------------

@st.cache_resource
def load_trained_models():
    return joblib.load(
        RESULT_DIR / "improved_energy_models.joblib"
    )

trained_models = load_trained_models()

lr_model = trained_models["lr_model"]
rf_model = trained_models["rf_model"]
features = trained_models["features"]

    

# ---------------- TITLE ----------------
st.title("Smart Energy Consumption Forecasting System")
st.caption("Energy Analysis | Carbon Footprint | Machine Learning")
            
st.caption(
    "Energy forecasting and estimated carbon emissions dashboard"
)

st.divider()


# ---------------- SIDEBAR ----------------

section = st.sidebar.radio(
    "Navigation",
    [
        "Overview",
        "Energy Analysis",
        "Carbon Analysis",
        "Model Performance",
        "Energy Calculator",
        "Quick Carbon Calculator",
        "Energy Prediction"
    ]
)

# ---------------- OVERVIEW ----------------

if section == "Overview":

    st.subheader("Welcome to Smart Energy Analytics")

    st.write(
        "Explore electricity consumption patterns, "
        "monitor carbon emissions, compare machine learning "
        "models, and forecast future energy consumption."
    )

    st.header("Project Overview")

    total_energy = daily["energy_kwh"].sum()
    total_co2 = daily["co2_kg"].sum()
    average_daily = daily["energy_kwh"].mean()

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "Total Energy Consumption",
        f"{total_energy:,.2f} kWh"
    )

    col2.metric(
        "Total CO₂ Emissions",
        f"{total_co2:,.2f} kg"
    )

    col3.metric(
        "Average Daily Energy",
        f"{average_daily:,.2f} kWh"
    )

    st.subheader("Monthly Energy Consumption")

    fig = px.line(
        monthly,
        x="month",
        y="energy_kwh",
        markers=True,
        title="Monthly Energy Consumption"
    )

    st.plotly_chart(fig, width="stretch")

    st.subheader("Monthly Carbon Emissions")

    fig = px.bar(
        monthly,
        x="month",
        y="co2_kg",
        title="Monthly CO₂ Emissions",
        color="co2_kg"
    )

    st.plotly_chart(fig, width="stretch")



# ---------------- ENERGY ANALYSIS ----------------

elif section == "Energy Analysis":

    st.header("Energy Consumption Analysis")

    st.subheader("Hourly Energy Consumption")

    fig = px.line(
        hourly,
        x="timestamp",
        y="energy_kwh",
        title="Hourly Energy Consumption"
    )

    st.plotly_chart(fig, width="stretch")

    st.subheader("Daily Energy Consumption")

    fig = px.line(
        daily,
        x="date",
        y="energy_kwh",
        title="Daily Energy Consumption"
    )

    st.plotly_chart(fig, width="stretch")

    st.subheader("Daily Energy Records")

    st.dataframe(
        daily,
        width="stretch"
    )

# ---------------- CARBON ANALYSIS ----------------

elif section == "Carbon Analysis":

    st.header("Carbon Footprint Analysis")

    total_co2 = daily["co2_kg"].sum()

    st.metric(
        "Total Estimated CO₂ Emissions",
        f"{total_co2:,.2f} kg"
    )

    fig = px.line(
        monthly,
        x="month",
        y="co2_kg",
        markers=True,
        title="Monthly CO₂ Emissions"
    )

    st.plotly_chart(fig, width="stretch")

    st.subheader("Monthly Carbon Records")

    st.dataframe(
        monthly,
        width="stretch"
    )

# ---------------- MODEL PERFORMANCE ----------------

elif section == "Model Performance":

    st.header("Machine Learning Model Performance")

    st.write(
        "Comparison of Linear Regression and Random Forest "
        "using chronological test data."
    )

    st.dataframe(
        models,
        width="stretch"
    )

    # Best Model Analysis
    best_mae = models.loc[models["MAE"].idxmin()]
    best_rmse = models.loc[models["RMSE"].idxmin()]
    best_mape = models.loc[models["MAPE"].idxmin()]

    st.subheader("Best Model Analysis")

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "Best MAE",
        f'{best_mae["MAE"]:.3f}',
        str(best_mae["Model"])
    )

    col2.metric(
        "Best RMSE",
        f'{best_rmse["RMSE"]:.3f}',
        str(best_rmse["Model"])
    )

    col3.metric(
        "Best MAPE",
        f'{best_mape["MAPE"]:.2f}%',
        str(best_mape["Model"])
    )

    # Model Error Comparison
    st.subheader("Model Error Comparison")

    metric = st.selectbox(
        "Select Evaluation Metric",
        ["MAE", "RMSE", "MAPE"]
    )

    fig = px.bar(
        models,
        x="Model",
        y=metric,
        color="Model",
        title=f"Model Comparison - {metric}"
    )

    st.plotly_chart(fig, width="stretch")
# ---------------- ENERGY CALCULATOR ----------------

elif section == "Energy Calculator":

    st.header("⚡ Electricity Energy Calculator")

    st.write(
        "Calculate energy consumption, electricity cost "
        "and estimated carbon emissions."
    )

    col1, col2 = st.columns(2)

    with col1:
        appliance = st.text_input(
            "Appliance Name",
            value="Air Conditioner"
        )

        watts = st.number_input(
            "Power Rating (Watts)",
            min_value=0.0,
            value=1500.0,
            step=100.0
        )

        hours = st.number_input(
            "Usage Hours per Day",
            min_value=0.0,
            max_value=24.0,
            value=8.0
        )

    with col2:
        days = st.number_input(
            "Number of Usage Days",
            min_value=1,
            max_value=365,
            value=30
        )

        rate = st.number_input(
            "Electricity Rate (₹ per kWh)",
            min_value=0.0,
            value=8.0
        )

        emission_factor = st.number_input(
            "Emission Factor (kg CO₂/kWh)",
            min_value=0.0,
            value=0.774,
            step=0.001,
            format="%.3f"
        )

    if st.button("Calculate Energy", width="stretch"):

        energy_per_day = (watts * hours) / 1000

        total_energy = energy_per_day * days

        electricity_cost = total_energy * rate

        carbon_emissions = total_energy * emission_factor

        st.divider()

        st.subheader(f"Results for {appliance}")

        c1, c2 = st.columns(2)

        c1.metric(
            "Daily Energy",
            f"{energy_per_day:.2f} kWh"
        )

        c2.metric(
            "Total Energy",
            f"{total_energy:.2f} kWh"
        )

        c3, c4 = st.columns(2)

        c3.metric(
            "Estimated Electricity Cost",
            f"₹{electricity_cost:,.2f}"
        )

        c4.metric(
            "Estimated CO₂ Emissions",
            f"{carbon_emissions:.2f} kg"
        )

        st.success("Energy calculation completed!")
# ---------------- QUICK CARBON CALCULATOR ----------------

elif section == "Quick Carbon Calculator":

    st.title("Quick Carbon Footprint Calculator")
    st.caption("Enter your own annual activity data. No household or travel quantities are assumed.")

    # Emission factors are calculation assumptions, not user activity values.
    GRID_FACTOR = 0.675  # kg CO2e per kWh; illustrative grid factor
    HEATING_FACTORS = {
        "Electricity": GRID_FACTOR,
        "LPG": 0.23,
        "Natural gas": 0.20,
        "Other / not sure": 0.25,
    }
    VEHICLE_FACTORS = {
        "Petrol": 0.18,
        "Diesel": 0.17,
        "Hybrid": 0.12,
        "Electric": 0.05,
    }  # illustrative kg CO2e per vehicle-km
    SHORT_FLIGHT_FACTOR = 0.25  # tonnes CO2e per return flight (illustrative)
    LONG_FLIGHT_FACTOR = 1.00  # tonnes CO2e per return flight (illustrative)
    DIET_FACTORS = {
        "Meat most days": 2.2,
        "Meat a few times a week": 1.8,
        "Mostly vegetarian": 1.5,
        "Vegan or fully plant-based": 1.2,
    }  # illustrative tonnes CO2e per person per year

    if "quick_step" not in st.session_state:
        st.session_state.quick_step = 0

    def reset_quick_calculator():
        keys_to_clear = [
            "quick_electricity_kwh", "quick_heating_kwh", "quick_people",
            "quick_heating_source", "quick_drive_km", "quick_vehicle",
            "quick_short_flights", "quick_long_flights", "quick_diet",
        ]
        for key in keys_to_clear:
            st.session_state.pop(key, None)
        st.session_state.quick_step = 0

    if st.session_state.quick_step == 0:
        st.subheader("⚡ Quick Calc")
        st.write("Enter your actual home energy use, driving distance, flights and diet to estimate your annual footprint.")
        st.info("Approximately 2 minutes")
        if st.button("Start the Quick Calc", type="primary"):
            st.session_state.quick_step = 1
            st.rerun()

    elif st.session_state.quick_step == 1:
        st.progress(25)
        st.caption("YOUR HOME · 1 OF 4")
        st.header("How much energy does your home use?")
        st.number_input("Annual household electricity use (kWh)", min_value=0.0, step=100.0, key="quick_electricity_kwh", help="Enter the annual value from your electricity bills. If you only have monthly bills, add the last 12 months.")
        st.selectbox("Main heating source", list(HEATING_FACTORS.keys()), key="quick_heating_source")
        st.number_input("Annual heating energy use (kWh)", min_value=0.0, step=100.0, key="quick_heating_kwh", help="Enter 0 if you do not use separate heating or do not have this information.")
        st.number_input("People sharing this home", min_value=1, max_value=50, step=1, key="quick_people")
        c1, c2 = st.columns(2)
        with c1:
            if st.button("Back", key="quick_home_back"):
                st.session_state.quick_step = 0
                st.rerun()
        with c2:
            if st.button("Continue", type="primary", key="quick_home_next"):
                st.session_state.quick_step = 2
                st.rerun()

    elif st.session_state.quick_step == 2:
        st.progress(50)
        st.caption("DRIVING · 2 OF 4")
        st.header("How much do you drive?")
        st.number_input("Total distance driven in a year (km)", min_value=0.0, step=100.0, key="quick_drive_km", help="Enter the total annual distance for the vehicle you are reporting.")
        st.selectbox("Vehicle type", list(VEHICLE_FACTORS.keys()), key="quick_vehicle")
        c1, c2 = st.columns(2)
        with c1:
            if st.button("Back", key="quick_drive_back"):
                st.session_state.quick_step = 1
                st.rerun()
        with c2:
            if st.button("Continue", type="primary", key="quick_drive_next"):
                st.session_state.quick_step = 3
                st.rerun()

    elif st.session_state.quick_step == 3:
        st.progress(75)
        st.caption("FLIGHTS · 3 OF 4")
        st.header("How many return flights did you take last year?")
        st.number_input("Short-haul return flights", min_value=0, step=1, key="quick_short_flights", help="Enter the actual number of short-haul return journeys.")
        st.number_input("Long-haul return flights", min_value=0, step=1, key="quick_long_flights", help="Enter the actual number of long-haul return journeys.")
        c1, c2 = st.columns(2)
        with c1:
            if st.button("Back", key="quick_flights_back"):
                st.session_state.quick_step = 2
                st.rerun()
        with c2:
            if st.button("Continue", type="primary", key="quick_flights_next"):
                st.session_state.quick_step = 4
                st.rerun()

    elif st.session_state.quick_step == 4:
        st.progress(100)
        st.caption("DIET · 4 OF 4")
        st.header("Which best matches your diet?")
        st.radio("Diet type", list(DIET_FACTORS.keys()), key="quick_diet")
        c1, c2 = st.columns(2)
        with c1:
            if st.button("Back", key="quick_diet_back"):
                st.session_state.quick_step = 3
                st.rerun()
        with c2:
            if st.button("Calculate my estimate", type="primary", key="quick_calculate"):
                st.session_state.quick_step = 5
                st.rerun()

    elif st.session_state.quick_step == 5:
        # Read the values entered manually in the four previous steps.
        people = int(st.session_state.get("quick_people", 1))
        electricity_kwh = float(st.session_state.get("quick_electricity_kwh", 0.0))
        heating_kwh = float(st.session_state.get("quick_heating_kwh", 0.0))
        heating_source = st.session_state.get("quick_heating_source", "Electricity")
        drive_km = float(st.session_state.get("quick_drive_km", 0.0))
        vehicle = st.session_state.get("quick_vehicle", "Petrol")
        short_flights = int(st.session_state.get("quick_short_flights", 0))
        long_flights = int(st.session_state.get("quick_long_flights", 0))
        diet = st.session_state.get("quick_diet", "Mostly vegetarian")

        # Annual estimated emissions per person, in tonnes CO2e.
        home_emissions = (
            electricity_kwh * GRID_FACTOR
            + heating_kwh * HEATING_FACTORS[heating_source]
        ) / 1000 / people
        driving_emissions = drive_km * VEHICLE_FACTORS[vehicle] / 1000
        flight_emissions = (
            short_flights * SHORT_FLIGHT_FACTOR
            + long_flights * LONG_FLIGHT_FACTOR
        )
        diet_emissions = DIET_FACTORS[diet]
        total_emissions = (
            home_emissions + driving_emissions
            + flight_emissions + diet_emissions
        )
        household_emissions = total_emissions * people

        # India reference average shown in the supplied design.
        india_average = 3.0

        st.markdown(
            """
            <style>
            .quick-result-card {
                background: #fffaf5;
                border: 1px solid #f0d8c8;
                border-radius: 20px;
                padding: 26px 28px;
                margin: 8px 0 18px 0;
            }
            .quick-result-eyebrow {
                color: #b85e3c;
                font-size: 12px;
                font-weight: 800;
                letter-spacing: 1.5px;
                text-transform: uppercase;
            }
            .quick-result-number {
                color: #d96735;
                font-size: 46px;
                font-weight: 700;
                line-height: 1.15;
            }
            .quick-result-subtitle {
                color: #68736d;
                font-size: 16px;
            }
            .quick-result-note {
                color: #68736d;
                font-size: 13px;
                line-height: 1.5;
            }
            </style>
            """,
            unsafe_allow_html=True
        )

        st.markdown(
            f"""
            <div class="quick-result-card">
                <div class="quick-result-eyebrow">Nice work, here's your estimate</div>
                <div style="margin-top:14px;">
                    <span class="quick-result-number">{total_emissions:.1f}</span>
                    <span class="quick-result-subtitle">
                        tonnes CO₂e a year, per person
                    </span>
                </div>
                <div style="font-size:16px; margin-top:8px;">
                    For reference, the India average is
                    <b>{india_average:.1f} tonnes per person.</b>
                </div>
            </div>
            """,
            unsafe_allow_html=True
        )

        cover_col, detail_col = st.columns([1, 2])
        with cover_col:
            cover_people = st.number_input(
                "Cover this many people",
                min_value=1,
                max_value=max(people, 1),
                value=1,
                step=1,
                key="quick_cover_people"
            )
        with detail_col:
            st.markdown(
                f"**Covering {cover_people} {'person' if cover_people == 1 else 'people'}:** "
                f"{total_emissions * cover_people:.1f} tonnes CO₂e. "
                f"Your household has {people} {'person' if people == 1 else 'people'}."
            )
            st.caption(
                f"Estimated emissions for the full household: "
                f"{household_emissions:.1f} tonnes CO₂e per year."
            )

        st.markdown("#### Your estimate compared with the India average")
        comparison_max = max(total_emissions, india_average, 1.0)
        you_width = min(100, total_emissions / comparison_max * 100)
        india_width = min(100, india_average / comparison_max * 100)

        st.markdown(
            f"""
            <div style="background:#fff4e9; padding:16px 18px; border-radius:16px;">
                <div style="display:flex; justify-content:space-between; font-weight:600;">
                    <span>You (estimated, per person)</span>
                    <span>{total_emissions:.1f} t</span>
                </div>
                <div style="height:10px; background:#f1d9ca; border-radius:20px; margin:7px 0 16px;">
                    <div style="height:10px; width:{you_width:.1f}%; background:#e96b2c; border-radius:20px;"></div>
                </div>
                <div style="display:flex; justify-content:space-between; font-weight:600;">
                    <span>India average</span>
                    <span>{india_average:.1f} t</span>
                </div>
                <div style="height:10px; background:#f1d9ca; border-radius:20px; margin:7px 0 0;">
                    <div style="height:10px; width:{india_width:.1f}%; background:#8da99b; border-radius:20px;"></div>
                </div>
            </div>
            """,
            unsafe_allow_html=True
        )

        if total_emissions > india_average:
            st.warning(
                "Your estimate is above the India reference average. "
                "This is an estimate, not a judgement."
            )
        else:
            st.info(
                "Your estimate is at or below the India reference average."
            )

        st.caption(
            "This is a rough estimate based on the information you entered. "
            "Emission factors are assumptions and actual emissions can vary. "
            "For a precise, auditable result, use verified factors for the "
            "relevant country, year and activity."
        )

        # Download Carbon Footprint Report
        report = pd.DataFrame({
            "Category": [
                "Home Energy",
                "Driving",
                "Flights",
                "Diet",
                "Total Per Person",
                "Total Household"
            ],
            "Estimated Emissions (tonnes CO2e)": [
                home_emissions,
                driving_emissions,
                flight_emissions,
                diet_emissions,
                total_emissions,
                household_emissions
            ]
        })

        csv_data = report.to_csv(index=False).encode("utf-8")

        st.download_button(
            label="📥 Download Carbon Report",
            data=csv_data,
            file_name="Quick_Carbon_Footprint_Report.csv",
            mime="text/csv",
            use_container_width=True
        )


        with st.expander("See your answers and detailed emissions breakdown"):
            answers = pd.DataFrame({
                "Input": [
                    "Annual electricity use", "Annual heating use",
                    "People in household", "Annual driving distance",
                    "Vehicle", "Short-haul return flights",
                    "Long-haul return flights", "Diet"
                ],
                "Your entry": [
                    f"{electricity_kwh:,.1f} kWh",
                    f"{heating_kwh:,.1f} kWh ({heating_source})",
                    people, f"{drive_km:,.1f} km", vehicle,
                    short_flights, long_flights, diet
                ],
            })
            st.dataframe(answers, hide_index=True, width="stretch")

            breakdown = pd.DataFrame({
                "Category": ["Home energy", "Driving", "Flights", "Diet"],
                "Emissions (tonnes CO₂e per person)": [
                    home_emissions, driving_emissions,
                    flight_emissions, diet_emissions
                ],
            })
            st.dataframe(breakdown, hide_index=True, width="stretch")
            st.plotly_chart(
                px.bar(
                    breakdown,
                    x="Category",
                    y="Emissions (tonnes CO₂e per person)",
                    color="Category",
                    title="Estimated annual emissions by category"
                ),
                width="stretch"
            )

        result_col1, result_col2 = st.columns(2)
        with result_col1:
            if st.button("Back to diet", key="quick_result_back"):
                st.session_state.quick_step = 4
                st.rerun()
        with result_col2:
            if st.button("Start again", type="primary", key="quick_restart"):
                reset_quick_calculator()
                st.rerun()

# ---------------- ENERGY PREDICTION ----------------

elif section == "Energy Prediction":

    st.header("Energy Consumption Prediction")

    st.write(
        "Predict next-hour electricity consumption "
        "using Linear Regression and Random Forest."
    )

    # Prepare historical data
    prediction_data = hourly[
        ["timestamp", "energy_kwh"]
    ].copy()

    prediction_data["timestamp"] = pd.to_datetime(
        prediction_data["timestamp"]
    )

    prediction_data["energy_kwh"] = pd.to_numeric(
        prediction_data["energy_kwh"],
        errors="coerce"
    )

    prediction_data = (
        prediction_data
        .dropna()
        .sort_values("timestamp")
        .reset_index(drop=True)
    )

    if len(prediction_data) < 168:

        st.warning(
            "At least 168 valid hourly readings are required."
        )

    else:

        # Check that the latest 168 readings are consecutive
        history = prediction_data.tail(168).copy()

        time_differences = (
            history["timestamp"].diff().dropna()
        )

        if not (time_differences == pd.Timedelta(hours=1)).all():

            st.warning(
                "The latest 168 readings contain missing hours. "
                "A reliable prediction cannot be generated yet."
            )

        else:

            energy = history["energy_kwh"].reset_index(drop=True)

            latest_timestamp = history["timestamp"].iloc[-1]

            next_timestamp = (
                latest_timestamp + pd.Timedelta(hours=1)
            )

            # Calculate the same features used during training
            prediction_features = {
                "previous_hour": energy.iloc[-1],
                "previous_24_hours": energy.iloc[-24],
                "previous_7_days": energy.iloc[-168],
                "average_24_hours": energy.tail(24).mean(),
                "average_7_days": energy.tail(168).mean(),
                "hour": next_timestamp.hour,
                "day": next_timestamp.day,
                "month": next_timestamp.month,
                "day_of_week": next_timestamp.dayofweek,
                "year": next_timestamp.year,
                "is_weekend": int(next_timestamp.dayofweek >= 5)
            }

            input_data = pd.DataFrame(
                [prediction_features],
                columns=features
            )

            # Generate predictions
            lr_prediction = float(
                lr_model.predict(input_data)[0]
            )

            rf_prediction = float(
                rf_model.predict(input_data)[0]
            )

            st.subheader("Prediction Results")

            col1, col2 = st.columns(2)

            col1.metric(
                "Linear Regression",
                f"{max(0, lr_prediction):.2f} kWh"
            )

            col2.metric(
                "Random Forest",
                f"{max(0, rf_prediction):.2f} kWh"
            )

            st.subheader("Prediction Details")

            st.write(
                "Prediction date and time:",
                next_timestamp.strftime("%d-%m-%Y %H:%M")
            )

            comparison = pd.DataFrame({
                "Model": [
                    "Linear Regression",
                    "Random Forest"
                ],
                "Predicted Energy (kWh)": [
                    max(0, lr_prediction),
                    max(0, rf_prediction)
                ]
            })

            st.plotly_chart(
                px.bar(
                    comparison,
                    x="Model",
                    y="Predicted Energy (kWh)",
                    color="Model",
                    title="Next-Hour Energy Prediction"
                ),
                width="stretch"
            )
            # Historical vs Predicted Energy Chart
            # Historical vs Predicted Energy Chart
            st.subheader("Historical vs Predicted Energy Consumption")

            chart_data = history.tail(24)[
                ["timestamp", "energy_kwh"]
            ].copy()

            chart_data = chart_data.rename(
                columns={"energy_kwh": "Actual Energy"}
            )

            chart_data["Linear Regression"] = np.nan
            chart_data["Random Forest"] = np.nan

            new_row = pd.DataFrame([{
                "timestamp": next_timestamp,
                "Actual Energy": np.nan,
                "Linear Regression": max(0, lr_prediction),
                "Random Forest": max(0, rf_prediction)
            }])

            chart_data = pd.concat(
                [chart_data, new_row],
                ignore_index=True
            )

            historical_chart = px.line(
                chart_data,
                x="timestamp",
                y=[
                    "Actual Energy",
                    "Linear Regression",
                    "Random Forest"
                ],
                markers=True,
                title="Actual and Next-Hour Predicted Energy"
            )

            historical_chart.update_layout(
                xaxis_title="Date and Time",
                yaxis_title="Energy Consumption (kWh)",
                legend_title="Energy Data"
            )

            st.plotly_chart(
                historical_chart,
                width="stretch"
            )

            # Download Prediction Results
            download_data = pd.DataFrame({
                "Model": [
                    "Linear Regression",
                    "Random Forest"
                ],
                "Predicted Energy (kWh)": [
                    max(0, lr_prediction),
                    max(0, rf_prediction)
                ],
                "Prediction Date": [
                    next_timestamp.strftime("%d-%m-%Y %H:%M"),
                    next_timestamp.strftime("%d-%m-%Y %H:%M")
                ]
            })

            csv_data = download_data.to_csv(
                index=False
            ).encode("utf-8")

            st.download_button(
                label="Download Prediction Results",
                data=csv_data,
                file_name="energy_prediction_results.csv",
                mime="text/csv"
            )

            st.success("Next-hour energy prediction completed!")

# ---------------- FOOTER ----------------

st.divider()

st.caption(
    "Smart Energy Consumption Forecasting and Carbon "
    "Footprint Analysis System"
)
