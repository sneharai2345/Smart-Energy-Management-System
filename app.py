"""Smart Energy Management System - polished dashboard (keeps your auth.py unchanged)."""
from datetime import timedelta
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from auth import create_database, register_user, login_user, reset_password

# ---------------- CONFIG: one place for every constant ----------------
GRID_FACTOR = 0.77        # kg CO2/kWh - matches your dataset; cite your source (e.g. CEA baseline)
INDIA_AVG_T = 3.0         # t CO2e per person - cite your source in the report
HEATING = {"Electricity": GRID_FACTOR, "LPG": 0.23, "Natural gas": 0.20, "Other / not sure": 0.25}
VEHICLE = {"Petrol": 0.18, "Diesel": 0.17, "Hybrid": 0.12, "Electric": 0.05}   # kg/km
DIET = {"Meat most days": 2.2, "Meat a few times a week": 1.8,
        "Mostly vegetarian": 1.5, "Vegan or fully plant-based": 1.2}          # t/yr
SHORT_FLIGHT, LONG_FLIGHT = 0.25, 1.00                                         # t per return flight
OK, PARTIAL = "Complete (90%+ of hours)", "Incomplete data"
BASE = Path(__file__).resolve().parent
DATA, RESULTS = BASE / "data" / "iiit_delhi", BASE / "results"
LABELS = {"energy_kwh": "Energy (kWh)", "co2_kg": "CO₂ (kg)", "month": "Month", "date": "Date",
          "timestamp": "Time", "avg_kwh_per_hour": "Avg energy (kWh per hour)"}
PAGES = ["Home", "Overview", "Energy Analysis", "Carbon Analysis", "Model Performance",
         "Energy Calculator", "Carbon Calculator", "Energy Prediction"]

st.set_page_config(page_title="Smart Energy Dashboard", page_icon="⚡", layout="wide")
create_database()


# ---------------- AUTH SCREEN ----------------
def auth_screen():
    st.title("⚡ Smart Energy Management System")
    st.write("Welcome! Please log in or register to continue.")
    login_tab, reg_tab = st.tabs(["Login", "Register"])

    with login_tab:
        with st.form("login_form"):
            user = st.text_input("Username", key="login_user")
            pw = st.text_input("Password", type="password", key="login_pw")
            go_login = st.form_submit_button("Login", type="primary")
        if go_login:
            user = user.strip()
            if login_user(user, pw):
                st.session_state.update(logged_in=True, username=user)
                st.rerun()
            st.error("Invalid username or password.")
        with st.expander("🔑 Forgot password?"):
            with st.form("reset_form"):
                ru = st.text_input("Username", key="reset_user")
                rc = st.text_input("Recovery code", key="reset_code")
                p1 = st.text_input("New password", type="password", key="reset_p1")
                p2 = st.text_input("Confirm new password", type="password", key="reset_p2")
                go_reset = st.form_submit_button("Reset password", type="primary")
            if go_reset:
                if p1 != p2:
                    st.error("Passwords do not match.")
                elif not ru.strip() or not rc.strip():
                    st.error("Please enter your username and recovery code.")
                else:
                    ok, msg = reset_password(ru.strip(), rc.strip(), p1)
                    (st.success if ok else st.error)(msg)

    with reg_tab:
        with st.form("register_form"):
            nu = st.text_input("Choose username", key="reg_user")
            p1 = st.text_input("Choose password (min 8 characters)", type="password", key="reg_p1")
            p2 = st.text_input("Confirm password", type="password", key="reg_p2")
            go_reg = st.form_submit_button("Register", type="primary")
        if go_reg:
            if p1 != p2:
                st.error("Passwords do not match.")
            else:
                ok, msg, code = register_user(nu.strip(), p1)
                if ok:
                    st.session_state.new_recovery = (nu.strip(), code)
                    st.success(msg)
                else:
                    st.error(msg)
        # Kept in session_state so it survives the rerun caused by the download button
        if "new_recovery" in st.session_state:
            name, code = st.session_state.new_recovery
            st.warning("Save your recovery code now. You need it if you forget your password.")
            st.code(code)
            st.download_button("📥 Download recovery code",
                               f"Username: {name}\nRecovery Code: {code}",
                               "My_Recovery_Code.txt", "text/plain")


if not st.session_state.get("logged_in"):
    auth_screen()
    st.stop()


# ---------------- DATA + MODELS ----------------
@st.cache_data
def load_data():
    hourly = pd.read_csv(DATA / "academic_building_hourly.csv", parse_dates=["timestamp"])
    daily = pd.read_csv(DATA / "academic_building_daily_carbon.csv", parse_dates=["date"])
    monthly = pd.read_csv(DATA / "academic_building_monthly_carbon.csv", parse_dates=["month"])
    models = pd.read_csv(RESULTS / "improved_model_comparison.csv")
    # Your hourly file has a timezone (UTC+05:30); drop it so it compares with plain dates
    for frame, col in ((hourly, "timestamp"), (daily, "date"), (monthly, "month")):
        if frame[col].dt.tz is not None:
            frame[col] = frame[col].dt.tz_localize(None)
    coverage = monthly["valid_hours"] / (monthly["month"].dt.days_in_month * 24)
    monthly["status"] = np.where(coverage >= 0.9, OK, PARTIAL)
    monthly["avg_kwh_per_hour"] = monthly["energy_kwh"] / monthly["valid_hours"]
    return hourly, daily, monthly, models


@st.cache_resource
def load_models():
    return joblib.load(RESULTS / "improved_energy_models.joblib")


try:
    hourly, daily, monthly, models = load_data()
except FileNotFoundError as err:
    st.error(f"Required file not found: {err}")
    st.stop()
series = hourly.set_index("timestamp")["energy_kwh"].asfreq("h")   # gaps become NaN

# ---------------- SIDEBAR (single navigation) ----------------
with st.sidebar:
    st.markdown(f"👤 **{st.session_state.username}**")
    page = st.radio("Navigation", PAGES, label_visibility="collapsed")
    if st.button("Logout", type="primary"):
        st.session_state.clear()
        st.rerun()

# ---------------- PAGES ----------------
if page == "Home":
    st.title("⚡ Smart Energy Management System")
    st.write("Monitor electricity use, forecast demand and estimate carbon emissions "
             "for an academic building.")
    c = st.columns(4)
    c[0].metric("Total energy", f"{daily['energy_kwh'].sum():,.0f} kWh")
    c[1].metric("Total CO₂", f"{daily['co2_kg'].sum() / 1000:,.1f} tonnes")
    c[2].metric("Average daily energy", f"{daily['energy_kwh'].mean():,.0f} kWh")
    c[3].metric("Hourly records", f"{len(hourly):,}")
    st.caption(f"Data period: {hourly['timestamp'].min():%d %b %Y} to {hourly['timestamp'].max():%d %b %Y}")
    st.info("Use the sidebar to explore analysis, model results, calculators and forecasts.")

elif page == "Overview":
    st.header("Project Overview")
    st.plotly_chart(px.line(monthly, x="month", y="avg_kwh_per_hour", markers=True, labels=LABELS,
                            title="Average hourly energy by month"), width="stretch")
    st.caption("Shown as average kWh per recorded hour, so months with missing readings "
               "are not mistaken for low consumption.")
    st.plotly_chart(px.bar(monthly, x="month", y="co2_kg", color="status", labels=LABELS,
                           color_discrete_map={OK: "#1f77b4", PARTIAL: "#c8c8c8"},
                           title="Monthly CO₂ emissions (grey = incomplete data)"), width="stretch")

elif page == "Energy Analysis":
    st.header("Energy Consumption Analysis")
    lo, hi = hourly["timestamp"].dt.date.min(), hourly["timestamp"].dt.date.max()
    rng = st.date_input("Date range", (hi - timedelta(days=30), hi), min_value=lo, max_value=hi)
    if len(rng) != 2:
        st.stop()
    start, end = pd.Timestamp(rng[0]), pd.Timestamp(rng[1]) + pd.Timedelta(days=1)
    sub = hourly[(hourly["timestamp"] >= start) & (hourly["timestamp"] < end)]
    st.plotly_chart(px.line(sub, x="timestamp", y="energy_kwh", labels=LABELS,
                            title="Hourly energy consumption"), width="stretch")
    d = daily[(daily["date"] >= start) & (daily["date"] < end)]
    st.plotly_chart(px.line(d, x="date", y="energy_kwh", labels=LABELS,
                            title="Daily energy consumption"), width="stretch")
    st.subheader("Typical weekly pattern (all data)")
    order = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
    heat = (hourly.assign(Hour=hourly["timestamp"].dt.hour, Day=hourly["timestamp"].dt.day_name())
            .pivot_table(index="Day", columns="Hour", values="energy_kwh", aggfunc="mean")
            .reindex(order))
    fig = px.imshow(heat, aspect="auto", color_continuous_scale="Blues",
                    labels=dict(color="kWh"))
    fig.update_xaxes(dtick=1)
    st.plotly_chart(fig, width="stretch")
    st.subheader("Daily records")
    st.dataframe(d.assign(date=d["date"].dt.strftime("%d %b %Y")), hide_index=True, width="stretch")

elif page == "Carbon Analysis":
    st.header("Carbon Footprint Analysis")
    st.metric("Total estimated CO₂", f"{daily['co2_kg'].sum() / 1000:,.1f} tonnes")
    st.plotly_chart(px.bar(monthly, x="month", y="co2_kg", color="status", labels=LABELS,
                           color_discrete_map={OK: "#1f77b4", PARTIAL: "#c8c8c8"},
                           title="Monthly CO₂ emissions"), width="stretch")
    st.caption(f"Estimated with a grid factor of {GRID_FACTOR} kg CO₂/kWh. "
               "Grey bars are months with under 90% of hours recorded.")
    st.dataframe(monthly.assign(month=monthly["month"].dt.strftime("%b %Y")),
                 hide_index=True, width="stretch")

elif page == "Model Performance":
    st.header("Machine Learning Model Performance")
    st.write("Linear Regression vs Random Forest, evaluated on chronological test data.")
    st.dataframe(models, hide_index=True, width="stretch")
    c = st.columns(4)
    for col, m in zip(c, ["MAE", "RMSE", "MAPE"]):
        best = models.loc[models[m].idxmin()]
        col.metric(f"Best {m}", f"{best[m]:.2f}", str(best["Model"]), delta_color="off")
    test = series.iloc[int(len(series) * 0.8):]
    base = (test - series.shift(168).loc[test.index]).abs().mean()
    c[3].metric("Naive baseline MAE", f"{base:.2f}", "same hour last week", delta_color="off")
    st.caption("Baseline is computed on roughly the last 20% of the data; your own test split may differ. "
               "A model is only useful if it beats this simple rule.")
    metric = st.selectbox("Metric", ["MAE", "RMSE", "MAPE"])
    st.plotly_chart(px.bar(models, x="Model", y=metric, color="Model",
                           title=f"Model comparison: {metric}"), width="stretch")

elif page == "Energy Calculator":
    st.header("⚡ Appliance Energy Calculator")
    with st.form("energy_calc"):
        a, b = st.columns(2)
        name = a.text_input("Appliance", "Air Conditioner")
        watts = a.number_input("Power rating (W)", 0.0, value=1500.0, step=100.0)
        hours = a.number_input("Hours per day", 0.0, 24.0, 8.0)
        days = b.number_input("Days of use", 1, 365, 30)
        rate = b.number_input("Electricity rate (₹/kWh)", 0.0, value=8.0)
        factor = b.number_input("Emission factor (kg CO₂/kWh)", 0.0, value=GRID_FACTOR, step=0.01)
        go_calc = st.form_submit_button("Calculate", type="primary")
    if go_calc:
        daily_kwh = watts * hours / 1000
        total = daily_kwh * days
        st.subheader(f"Results for {name}")
        c = st.columns(4)
        c[0].metric("Daily energy", f"{daily_kwh:.2f} kWh")
        c[1].metric("Total energy", f"{total:.2f} kWh")
        c[2].metric("Cost", f"₹{total * rate:,.2f}")
        c[3].metric("CO₂", f"{total * factor:.2f} kg")

elif page == "Carbon Calculator":
    st.header("Carbon Footprint Calculator")
    st.caption("Enter your annual figures. Results are rough estimates, not audited values.")
    with st.form("carbon_form"):
        st.subheader("Home")
        a, b = st.columns(2)
        elec = a.number_input("Electricity use (kWh/year)", 0.0, step=100.0)
        heat_src = b.selectbox("Heating source", list(HEATING))
        heat_kwh = a.number_input("Heating energy (kWh/year, 0 if none)", 0.0, step=100.0)
        people = int(b.number_input("People sharing the home", 1, 50, 1))
        st.subheader("Travel")
        a, b = st.columns(2)
        km = a.number_input("Distance driven (km/year)", 0.0, step=100.0)
        vehicle = b.selectbox("Vehicle", list(VEHICLE))
        short = int(a.number_input("Short-haul return flights", 0, step=1))
        long_ = int(b.number_input("Long-haul return flights", 0, step=1))
        st.subheader("Diet")
        diet = st.radio("Diet type", list(DIET), horizontal=True)
        go_carbon = st.form_submit_button("Calculate my estimate", type="primary")
    if go_carbon:
        if elec + heat_kwh + km + short + long_ == 0:
            st.session_state.pop("carbon", None)
            st.warning("No home, driving or flight data entered. Please fill in your figures.")
        else:
            parts = {"Home energy": (elec * GRID_FACTOR + heat_kwh * HEATING[heat_src]) / 1000 / people,
                     "Driving": km * VEHICLE[vehicle] / 1000,
                     "Flights": short * SHORT_FLIGHT + long_ * LONG_FLIGHT,
                     "Diet": DIET[diet]}
            st.session_state.carbon = parts
    if "carbon" in st.session_state:
        parts = st.session_state.carbon
        total = sum(parts.values())
        st.metric("Your estimate", f"{total:.1f} tonnes CO₂e per year",
                  f"{total - INDIA_AVG_T:+.1f} t vs India average ({INDIA_AVG_T} t)", delta_color="inverse")
        df = pd.DataFrame({"Category": parts.keys(), "Tonnes CO₂e": parts.values()})
        st.plotly_chart(px.bar(df, x="Category", y="Tonnes CO₂e", color="Category",
                               title="Estimated annual emissions per person"), width="stretch")
        st.download_button("📥 Download report", df.to_csv(index=False).encode(),
                           "carbon_report.csv", "text/csv")
        st.caption("Emission factors are illustrative assumptions; use verified factors for precise results.")

elif page == "Energy Prediction":
    st.header("Energy Consumption Prediction")
    try:  # models load only on this page, so the other pages still work if memory is tight
        bundle = load_models()
    except (MemoryError, FileNotFoundError) as err:
        st.error(f"Could not load the trained models ({type(err).__name__}). "
                 "Close other programs, restart the app and try again.")
        st.stop()
    lr_model, rf_model, features = bundle["lr_model"], bundle["rf_model"], bundle["features"]
    st.write("Pick any hour in the dataset to compare predictions with the actual value, "
             "or choose the hour after the last record for a true forecast.")
    last = series.index[-1]
    mode = st.radio("Mode", ["Forecast the next hour", "Check a past hour"], horizontal=True)
    if mode == "Forecast the next hour":
        target = last + pd.Timedelta(hours=1)
    else:
        a, b = st.columns(2)
        day = a.date_input("Date", last.date(),
                           min_value=(series.index[0] + timedelta(days=8)).date(),
                           max_value=last.date())
        hr = b.selectbox("Hour", range(24), index=12, format_func=lambda h: f"{h:02d}:00")
        target = pd.Timestamp(day) + pd.Timedelta(hours=hr)
        if target > last:
            st.warning("That hour is after the last record. Pick an earlier time.")
            st.stop()
    window = series.reindex(pd.date_range(target - pd.Timedelta(hours=168), periods=168, freq="h"))
    if window.isna().any():
        st.warning("The previous 7 days have missing hours. Please pick another time.")
        st.stop()
    x = window.to_numpy()
    feat = {"previous_hour": x[-1], "previous_24_hours": x[-24], "previous_7_days": x[-168],
            "average_24_hours": x[-24:].mean(), "average_7_days": x.mean(),
            "hour": target.hour, "day": target.day, "month": target.month,
            "day_of_week": target.day_of_week, "year": target.year,
            "is_weekend": int(target.day_of_week >= 5)}
    row = pd.DataFrame([feat], columns=features)
    preds = {"Linear Regression": max(0.0, float(lr_model.predict(row)[0])),
             "Random Forest": max(0.0, float(rf_model.predict(row)[0]))}
    actual = series.get(target, np.nan)

    st.subheader(f"Prediction for {target:%d %b %Y, %H:%M}")
    c = st.columns(3)
    for col, (m, v) in zip(c, preds.items()):
        col.metric(m, f"{v:.2f} kWh",
                   None if np.isnan(actual) else f"{v - actual:+.2f} vs actual", delta_color="off")
    c[2].metric("Actual", "Not recorded yet" if np.isnan(actual) else f"{actual:.2f} kWh")

    recent = series.loc[target - pd.Timedelta(hours=48): target - pd.Timedelta(hours=1)]
    fig = go.Figure(go.Scatter(x=recent.index, y=recent.values, mode="lines+markers", name="Actual (history)"))
    for (m, v), colour in zip(preds.items(), ["#ef553b", "#00cc96"]):
        fig.add_trace(go.Scatter(x=[recent.index[-1], target], y=[recent.iloc[-1], v], name=m,
                                 mode="lines+markers", line=dict(dash="dash", color=colour)))
    if not np.isnan(actual):
        fig.add_trace(go.Scatter(x=[target], y=[actual], name="Actual (target hour)", mode="markers",
                                 marker=dict(size=12, symbol="star", color="black")))
    fig.update_layout(title="Last 48 hours and next-hour prediction",
                      xaxis_title="Date and time", yaxis_title="Energy (kWh)")
    st.plotly_chart(fig, width="stretch")
    out = pd.DataFrame({"Model": preds.keys(), "Predicted (kWh)": preds.values(),
                        "For": f"{target:%d-%m-%Y %H:%M}"})
    st.download_button("Download prediction", out.to_csv(index=False).encode(),
                       "energy_prediction.csv", "text/csv")

st.divider()
st.caption("Smart Energy Consumption Forecasting and Carbon Footprint Analysis System")