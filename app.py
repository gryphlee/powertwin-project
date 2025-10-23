# app.py
import streamlit as st
import pandas as pd
import numpy as np
from datetime import datetime
import traceback
import base64
import plotly.graph_objects as go # Import Plotly

# Import our custom modules
# (Make sure these files exist and are correct)
from simulation import (
    simulate_irradiance,
    calculate_pv_generation,
    simulate_load,
    run_simulation,
    generate_mock_sensor_data
)
from maintenance import (
    train_anomaly_model,
    predict_anomalies,
    get_maintenance_suggestions
)
from reporting import create_report
from chatbot import get_chatbot_response

# --- Page Config ---
st.set_page_config(
    page_title="PowerTwin Demo",
    page_icon=None, # Removed emoji
    layout="wide"
)

# --- Custom CSS for Lab Style ---
st.markdown("""
<style>
    /* General adjustments */
    .block-container {
        padding-top: 1rem; padding-bottom: 2rem; padding-left: 2%; padding-right: 2%;
        background-color: #0b0f17; color: #e0e0e0;
    }
    .stApp { background-color: #0b0f17; color: #e0e0e0; }
    h1, h2, h3 { color: #00ffff; text-shadow: 0 0 5px rgba(0, 255, 255, 0.5); }
    h4, h5, h6 { color: #87CEEB; }

    /* Sidebar adjustments */
    [data-testid="stSidebar"] > div:first-child { background-color: #1a1a1a; }

    /* --- Grid Background --- */
    .grid-background {
        background-color: #0d121c; border-radius: 15px; padding: 15px;
        border: 1px solid rgba(0, 255, 255, 0.2); box-shadow: 0 0 15px rgba(0, 255, 255, 0.2);
        background-image:
            linear-gradient(0deg, transparent 24%, rgba(0,255,255,0.05) 25%, rgba(0,255,255,0.05) 26%, transparent 27%, transparent 74%, rgba(0,255,255,0.05) 75%, rgba(0,255,255,0.05) 76%, transparent 77%, transparent),
            linear-gradient(90deg, transparent 24%, rgba(0,255,255,0.05) 25%, rgba(0,255,255,0.05) 26%, transparent 27%, transparent 74%, rgba(0,255,255,0.05) 75%, rgba(0,255,255,0.05) 76%, transparent 77%, transparent);
        background-size: 40px 40px; background-position: center center;
        min-height: 250px;
        display: flex; flex-direction: column;
        height: 100%; /* Ensure container tries to fill height */
    }

    /* Hologram image container - inherits grid-background */
    .hologram-container {
        display: flex;
        justify-content: flex-start; /* KEEP: Align items to the start (left) */
        align-items: center; /* Vertically center image if container is taller */
        padding: 0px !important; /* Force no padding */
        margin: 0px !important; /* Force no margin */
        position: relative; width: 100%; overflow: hidden;
        /* Inherit grid background from parent div */
        background: none; border: none; box-shadow: none; border-radius: 0; min-height: 0;
    }

    /* Hologram image styling */
    .hologram-image img {
        border-radius: 8px; box-shadow: 0 0 20px rgba(0, 255, 255, 0.6), 0 0 40px rgba(0, 255, 255, 0.4);
        transition: transform 0.2s ease-in-out, box-shadow 0.2s ease-in-out;
        width: 85% !important; max-width: 650px; height: auto; display: block; /* Increased width */
        margin-left: 0 !important; /* FORCE ALIGN LEFT */
        margin-right: auto !important;
        object-fit: contain;
    }
    .hologram-image img:hover {
        transform: scale(1.01); box-shadow: 0 0 30px rgba(0, 255, 255, 0.8), 0 0 60px rgba(0, 255, 255, 0.6);
    }

    /* Tab styling */
    .stTabs [data-baseweb="tab-list"] button [data-testid="stMarkdownContainer"] p { font-size: 1.1em; font-weight: bold; color: #e0e0e0; }
    .stTabs [data-baseweb="tab-list"] { gap: 15px; }
    .stTabs [data-baseweb="tab-list"] button { background-color: #1a1a1a; border-radius: 8px 8px 0 0; padding: 10px 15px; color: #ddd; border: 1px solid rgba(0, 255, 255, 0.1); }
    .stTabs [data-baseweb="tab-list"] button:hover { color: #00ffff; background-color: #1f2a38; }
    .stTabs [data-baseweb="tab-list"] button[aria-selected="true"] { background-color: #003333; color: #00ffff; border-bottom: 2px solid #00ffff; box-shadow: 0 2px 10px rgba(0, 255, 255, 0.3); }

    /* Status indicators column - uses grid-background */
    .status-indicators {
        padding-left: 1rem; padding-right: 1rem;
        display: flex; flex-direction: column;
        height: 100%;
        justify-content: flex-start; /* Stack items from the top */
    }
    .status-indicators .stMetric {
        background-color: rgba(0, 51, 51, 0.3); border-radius: 5px; padding: 0.5rem 1rem; margin-bottom: 0.8rem;
        border: 1px solid rgba(0, 255, 255, 0.15); box-shadow: 0 0 8px rgba(0, 255, 255, 0.1);
    }
    .status-indicators .stMetric > label { color: #00ffff; font-weight: bold; font-size: 0.9em; }
    .status-indicators .stMetric > div { font-size: 1.6em; color: #ffffff !important; }
    .status-indicators .stMetric > div > div { color: #ffffff !important; }

    /* Subheader in status indicators */
    .status-indicators h3, .status-indicators h4, .status-indicators h5 { color: #00ffff; text-shadow: 0 0 5px rgba(0, 255, 255, 0.5); margin-bottom: 0.5rem; }

    /* Health chart styling */
    .status-indicators div[data-testid="stLineChart"] {
        height: 100px !important;
        margin-bottom: 0.5rem;
        margin-top: 0.5rem;
        width: 100%;
    }
     .status-indicators p { /* Style chart label */
         color: #87CEEB; font-size: 0.9em; margin-bottom: 0.2rem;
     }
     /* Style for Alert text */
     .alert-item { color: #ff4b4b; font-size: 0.9em; margin-bottom: 0.3rem; }
     .no-alerts { color: #3dd56d; font-size: 0.9em; }
     /* Style for Scenario Context text */
     .scenario-context { font-size: 0.9em; color: #aaaaaa; margin-bottom: 0.3rem; }


    /* Component Vitals on the right */
    div[data-testid="stVerticalBlock"] > div[style*="flex-direction: column;"] > div[data-testid="stVerticalBlock"][class*="st-emotion-cache"] {
        background-color: #0d121c; border-radius: 15px; padding: 15px;
        border: 1px solid rgba(0, 255, 255, 0.2); box-shadow: 0 0 15px rgba(0, 255, 255, 0.2);
    }
    div[data-testid="stVerticalBlock"] > div[style*="flex-direction: column;"] > div[data-testid="stVerticalBlock"][class*="st-emotion-cache"] .stMetric {
        background-color: rgba(0, 51, 51, 0.2); border-radius: 5px; padding: 0.5rem 1rem; margin-bottom: 0.8rem;
        border: 1px solid rgba(0, 255, 255, 0.15); box-shadow: 0 0 8px rgba(0, 255, 255, 0.1);
    }
    div[data-testid="stVerticalBlock"] > div[style*="flex-direction: column;"] > div[data-testid="stVerticalBlock"][class*="st-emotion-cache"] .stMetric > label { color: #00ffff; font-weight: bold; font-size: 0.9em; }
    div[data-testid="stVerticalBlock"] > div[style*="flex-direction: column;"] > div[data-testid="stVerticalBlock"][class*="st-emotion-cache"] .stMetric > div { font-size: 1.6em; color: #ffffff !important; }
     div[data-testid="stVerticalBlock"] > div[style*="flex-direction: column;"] > div[data-testid="stVerticalBlock"][class*="st-emotion-cache"] .stMetric > div > div { color: #ffffff !important; }

    /* Dataframe styling */
    .stDataFrame { border: 1px solid rgba(0, 255, 255, 0.2); box-shadow: 0 0 10px rgba(0, 255, 255, 0.1); border-radius: 10px; }
    .stDataFrame thead th { background-color: #003333 !important; color: #00ffff !important; border-bottom: 1px solid #00ffff !important; }
    .stDataFrame tbody tr:nth-child(even) { background-color: rgba(0, 51, 51, 0.1) !important; }
    .stDataFrame tbody tr:nth-child(odd) { background-color: rgba(0, 51, 51, 0.05) !important; }
    .stDataFrame tbody td { color: #e0e0e0 !important; }

    /* Style the radio button for view selection */
    div[role="radiogroup"] > label { background-color: #1a1a1a; padding: 5px 10px; border-radius: 5px; margin-right: 10px; border: 1px solid rgba(0, 255, 255, 0.2); color: #e0e0e0; }
    div[role="radiogroup"] label[data-baseweb="radio"] span { color: #e0e0e0; }
    div[role="radiogroup"] label[data-baseweb="radio"] input:checked + div { background-color: #00ffff !important; border-color: #00ffff !important; }

</style>
""", unsafe_allow_html=True)
# --- [END] Custom CSS ---


# --- Initialize Session State ---
if 'simulation_done' not in st.session_state: st.session_state.simulation_done = False
if 'results_df' not in st.session_state: st.session_state.results_df = pd.DataFrame()
if 'kpis' not in st.session_state: st.session_state.kpis = {}
if 'suggestions' not in st.session_state: st.session_state.suggestions = []
if 'overall_health' not in st.session_state: st.session_state.overall_health = 100.0
if 'live_pv' not in st.session_state: st.session_state.live_pv = 0.0
if 'live_load' not in st.session_state: st.session_state.live_load = 0.0
if 'live_soc' not in st.session_state: st.session_state.live_soc = 0.0
if 'trained_features' not in st.session_state: st.session_state.trained_features = []
if 'current_cloud_multiplier' not in st.session_state: st.session_state.current_cloud_multiplier = 1.0
if 'current_load_multiplier' not in st.session_state: st.session_state.current_load_multiplier = 1.0
if 'current_batt_kwh' not in st.session_state: st.session_state.current_batt_kwh = 20.0
if 'selected_view' not in st.session_state: st.session_state.selected_view = "Engineer View"
if 'scenario_A' not in st.session_state: st.session_state.scenario_A = None
if 'scenario_B' not in st.session_state: st.session_state.scenario_B = None
# Advanced Engineer Params
if 'pv_degradation_rate' not in st.session_state: st.session_state.pv_degradation_rate = 0.5
if 'batt_cycle_degradation' not in st.session_state: st.session_state.batt_cycle_degradation = 0.2
if 'batt_calendar_aging' not in st.session_state: st.session_state.batt_calendar_aging = 2.0
if 'ambient_temp' not in st.session_state: st.session_state.ambient_temp = 25.0
if 'maintenance_interval' not in st.session_state: st.session_state.maintenance_interval = 26
if 'maintenance_effectiveness' not in st.session_state: st.session_state.maintenance_effectiveness = 20.0
# Cost & Grid Params
if 'electricity_cost' not in st.session_state: st.session_state.electricity_cost = 10.0
if 'battery_replacement_cost' not in st.session_state: st.session_state.battery_replacement_cost = 15000.0
if 'grid_buy_price' not in st.session_state: st.session_state.grid_buy_price = 10.0
if 'grid_sell_price' not in st.session_state: st.session_state.grid_sell_price = 4.0
# List I: AI & Model Parameters
if 'anomaly_confidence_level' not in st.session_state: st.session_state.anomaly_confidence_level = 95.0
if 'prediction_horizon' not in st.session_state: st.session_state.prediction_horizon = 24
if 'sampling_rate' not in st.session_state: st.session_state.sampling_rate = 1
if 'window_size' not in st.session_state: st.session_state.window_size = 120 # Updated default
if 'model_refresh_interval' not in st.session_state: st.session_state.model_refresh_interval = 24
if 'feature_selection' not in st.session_state: st.session_state.feature_selection = ['Temperature', 'Vibration', 'Voltage']
if 'model_type' not in st.session_state: st.session_state.model_type = 'LSTM'
if 'loss_function' not in st.session_state: st.session_state.loss_function = 'MAE'
if 'optimizer' not in st.session_state: st.session_state.optimizer = 'Adam'
if 'learning_rate' not in st.session_state: st.session_state.learning_rate = 0.001
if 'batch_size' not in st.session_state: st.session_state.batch_size = 32
if 'epochs' not in st.session_state: st.session_state.epochs = 50
if 'confidence_decay_rate' not in st.session_state: st.session_state.confidence_decay_rate = 0.95
if 'noise_filtering_strength' not in st.session_state: st.session_state.noise_filtering_strength = 0.5
if 'anomaly_detection_sensitivity' not in st.session_state: st.session_state.anomaly_detection_sensitivity = 'Medium'
# List II: System Intelligence & Agentic Behavior
if 'autonomy_mode' not in st.session_state: st.session_state.autonomy_mode = 'Semi-Auto'
if 'action_policy' not in st.session_state: st.session_state.action_policy = 'Require Confirmation'
if 'reasoning_depth' not in st.session_state: st.session_state.reasoning_depth = 5
if 'memory_retention_window' not in st.session_state: st.session_state.memory_retention_window = 7
if 'task_planning_horizon' not in st.session_state: st.session_state.task_planning_horizon = 24
if 'feedback_loop_strength' not in st.session_state: st.session_state.feedback_loop_strength = 0.5
if 'safety_override_threshold' not in st.session_state: st.session_state.safety_override_threshold = 99.0
if 'agent_collaboration_mode' not in st.session_state: st.session_state.agent_collaboration_mode = 'Solo'
# List III: Data & Sensor Parameters
if 'sensor_calibration_offsets' not in st.session_state: st.session_state.sensor_calibration_offsets = "+0.1V, -0.5C"
if 'data_normalization_type' not in st.session_state: st.session_state.data_normalization_type = 'Z-Score'
if 'outlier_removal_rule' not in st.session_state: st.session_state.outlier_removal_rule = 'IQR (1.5)'
if 'missing_data_imputation' not in st.session_state: st.session_state.missing_data_imputation = 'Predictive'
if 'signal_latency_tolerance' not in st.session_state: st.session_state.signal_latency_tolerance = 50
if 'sensor_health_interval' not in st.session_state: st.session_state.sensor_health_interval = 60
if 'comm_protocol' not in st.session_state: st.session_state.comm_protocol = 'MQTT'
if 'compression_mode' not in st.session_state: st.session_state.compression_mode = 'Gzip'
# List IV: Alerting & Notification System
if 'alert_threshold' not in st.session_state: st.session_state.alert_threshold = ['Warning', 'Critical']
if 'alert_cooldown' not in st.session_state: st.session_state.alert_cooldown = 10
if 'notification_channels' not in st.session_state: st.session_state.notification_channels = ['Dashboard', 'Email']
if 'escalation_chain' not in st.session_state: st.session_state.escalation_chain = "Engineer -> Manager -> Director"
if 'auto_ticketing' not in st.session_state: st.session_state.auto_ticketing = True
if 'viz_theme' not in st.session_state: st.session_state.viz_theme = 'Dark (Cyan)'
# List V: Integration & Output
if 'api_endpoints' not in st.session_state: st.session_state.api_endpoints = "https://api.power4all.com/v1/alerts"
if 'db_logging_mode' not in st.session_state: st.session_state.db_logging_mode = 'Processed'
if 'edge_vs_cloud_inference' not in st.session_state: st.session_state.edge_vs_cloud_inference = True # True=Edge
if 'data_retention_policy' not in st.session_state: st.session_state.data_retention_policy = 365
if 'digital_twin_sync_interval' not in st.session_state: st.session_state.digital_twin_sync_interval = 5
if 'external_ai_model' not in st.session_state: st.session_state.external_ai_model = 'ONNX'
# List VI: Security & Access Control
if 'user_roles' not in st.session_state: st.session_state.user_roles = ['Admin', 'Engineer']
if 'model_encryption_key' not in st.session_state: st.session_state.model_encryption_key = "key_****************"
if 'audit_log_retention' not in st.session_state: st.session_state.audit_log_retention = 90
if 'auth_type' not in st.session_state: st.session_state.auth_type = 'JWT'
if 'tamper_detection_mode' not in st.session_state: st.session_state.tamper_detection_mode = True
# List VII: Performance & Compute
if 'gpu_cpu_allocation' not in st.session_state: st.session_state.gpu_cpu_allocation = 80
if 'parallel_threads' not in st.session_state: st.session_state.parallel_threads = 8
if 'cache_size' not in st.session_state: st.session_state.cache_size = 1024
if 'latency_budget' not in st.session_state: st.session_state.latency_budget = 100
if 'failover_node_address' not in st.session_state: st.session_state.failover_node_address = "10.0.0.254"


# --- AI Model Training (Cached) ---
@st.cache_resource(show_spinner="Initializing AI Model...")
def get_trained_model():
    print("--- Training AI Model (This runs only once) ---")
    TIMESTEPS_PER_HOUR = 4; TOTAL_TIMESTEPS = 24 * TIMESTEPS_PER_HOUR
    try:
        base_irradiance = simulate_irradiance(TOTAL_TIMESTEPS, 1.0); base_load = simulate_load(TOTAL_TIMESTEPS, 1.0)
        pv_gen = calculate_pv_generation(base_irradiance, 150, 0.18, 0.85)
        healthy_sim_df = run_simulation(
            E_batt_kwh=20.0, SOC_initial_pct=50, SOC_min_pct=20, SOC_max_pct=100.0,
            eta_charge=0.95, eta_discharge=0.95,
            pv_generation_w=pv_gen, load_profile_w=base_load,
            timesteps_per_hour=TIMESTEPS_PER_HOUR
        )
        healthy_sensor_df = generate_mock_sensor_data(healthy_sim_df.copy())
        required_cols = ['battery_temp_c', 'inverter_temp_c', 'voltage_spikes', 'vibration_hz']
        if not all(col in healthy_sensor_df.columns for col in required_cols):
             missing = [col for col in required_cols if col not in healthy_sensor_df.columns]
             raise ValueError(f"Sensor data generation failed: Missing {missing}")
        model, scaler, trained_features = train_anomaly_model(healthy_sensor_df)
        return model, scaler, trained_features
    except ValueError as e:
        st.error(f"Error during initial model training: {e}"); st.warning("Check simulation/maintenance files."); st.stop()
    except Exception as e:
        st.error(f"Unexpected error during model training: {e}"); st.exception(e); st.stop()

# --- Load model AND Features ---
try:
    model, scaler, trained_features = get_trained_model()
    if trained_features:
        st.session_state.trained_features = trained_features
    elif 'trained_features' not in st.session_state or not st.session_state.trained_features:
         st.error("Critical error: AI model features failed to load."); st.stop()
except Exception as e:
    st.error("Critical error loading AI model."); st.exception(e); st.stop()


# --- Sidebar ---
with st.sidebar:
    st.title("PowerTwin Sandbox"); st.markdown("Tune parameters to run a simulation.")
    
    # --- Basic Parameters ---
    with st.expander("Scenario Parameters", expanded=True):
        force_battery_issue = st.checkbox("Simulate Battery Overheating"); force_inverter_issue = st.checkbox("Simulate Inverter Stress")
        cloud_multiplier = st.slider("Cloud Cover (PV Reduction)", 0.2, 1.0, st.session_state.current_cloud_multiplier, 0.1); load_multiplier = st.slider("Load Multiplier", 0.5, 2.0, st.session_state.current_load_multiplier, 0.1)
    
    with st.expander("PV Parameters", expanded=False):
        A_panel = st.slider("Total Panel Area (m²)", 50, 500, 150); eta_panel = st.slider("Panel Efficiency (η)", 0.15, 0.25, 0.18, 0.01); PR = st.slider("Performance Ratio (PR)", 0.7, 0.95, 0.85, 0.05)
    
    with st.expander("Battery Parameters", expanded=False):
        E_batt_kwh = st.slider("Battery Capacity (kWh)", 5.0, 100.0, st.session_state.current_batt_kwh, 0.5); SOC_initial_pct = st.slider("Initial SOC (%)", 0, 100, 50); SOC_min_pct = st.slider("Minimum SOC (%)", 10, 30, 20); eta_charge = st.slider("Charge Efficiency (η)", 0.85, 0.98, 0.95, 0.01); eta_discharge = st.slider("Discharge Efficiency (η)", 0.85, 0.98, 0.95, 0.01)

    # --- Advanced Parameters ---
    with st.expander("Advanced Simulation (Engineer)", expanded=False):
        st.subheader("Component Degradation"); pv_degradation_rate = st.slider("PV Degradation (%/year)", 0.1, 2.0, st.session_state.pv_degradation_rate, 0.1); batt_cycle_degradation = st.slider("Batt. Cycle Degradation (%/100 cycles)", 0.05, 1.0, st.session_state.batt_cycle_degradation, 0.05); batt_calendar_aging = st.slider("Batt. Calendar Aging (%/year)", 0.5, 5.0, st.session_state.batt_calendar_aging, 0.1)
        st.subheader("Environmental Factors"); ambient_temp = st.slider("Avg. Ambient Temp (°C)", 15.0, 45.0, st.session_state.ambient_temp, 0.5)
        st.subheader("Maintenance Strategy"); maintenance_interval = st.slider("PM Interval (Weeks)", 4, 52, st.session_state.maintenance_interval, 1); maintenance_effectiveness = st.slider("PM Effectiveness (% Health Restore)", 5.0, 50.0, st.session_state.maintenance_effectiveness, 1.0)
    
    with st.expander("Grid & Economics", expanded=False):
        grid_buy_price = st.number_input("Grid Buy Price (PHP/kWh)", min_value=0.0, value=st.session_state.grid_buy_price, step=0.5, format="%.2f", help="Cost to buy from grid."); grid_sell_price = st.number_input("Grid Sell Price (PHP/kWh)", min_value=0.0, value=st.session_state.grid_sell_price, step=0.1, format="%.2f", help="Feed-in Tariff. Set 0 if N/A.")
        electricity_cost = st.number_input("Baseline Grid Cost (PHP/kWh)", min_value=0.0, value=st.session_state.electricity_cost, step=0.5, format="%.2f", help="Used for savings calculation.")
        battery_replacement_cost = st.number_input("Battery Replacement Cost (PHP/kWh)", min_value=0.0, value=st.session_state.battery_replacement_cost, step=500.0, format="%.2f")

    # --- [START] NEW ADVANCED EXPANDERS ---
    with st.expander("AI & Model Parameters", expanded=False):
        st.markdown("I. AI & Model Parameters"); anomaly_confidence_level = st.slider("Anomaly Confidence Level (%)", 80.0, 99.9, st.session_state.anomaly_confidence_level, 0.1); prediction_horizon = st.slider("Prediction Horizon (hours)", 1, 168, st.session_state.prediction_horizon, 12); sampling_rate = st.number_input("Sampling Rate (Hz)", 1, 1000, st.session_state.sampling_rate, 1); window_size = st.slider("Window Size (samples)", 20, 2000, st.session_state.window_size, 120); model_refresh_interval = st.slider("Model Refresh Interval (hours)", 1, 168, st.session_state.model_refresh_interval, 24); feature_selection = st.multiselect("Feature Selection Toggle", ['Temperature', 'Voltage', 'Vibration', 'Power Output'], default=st.session_state.feature_selection); model_type = st.selectbox("Model Type Selector", ['LSTM', 'ARIMA', 'Transformer', 'Prophet', 'Hybrid'], index=0); loss_function = st.selectbox("Loss Function Selection", ['MAE', 'MSE', 'Huber'], index=0); optimizer = st.selectbox("Optimizer", ['Adam', 'SGD', 'RMSProp'], index=0); learning_rate = st.number_input("Learning Rate", 0.0001, 0.1, st.session_state.learning_rate, 0.0001, format="%.4f"); batch_size = st.number_input("Batch Size", 8, 512, st.session_state.batch_size, 32); epochs = st.number_input("Epochs", 10, 200, st.session_state.epochs, 50); confidence_decay_rate = st.slider("Confidence Decay Rate", 0.8, 1.0, st.session_state.confidence_decay_rate, 0.01); noise_filtering_strength = st.slider("Noise Filtering Strength", 0.0, 1.0, st.session_state.noise_filtering_strength, 0.1); anomaly_detection_sensitivity = st.selectbox("Anomaly Detection Sensitivity", ['Low', 'Medium', 'High'], index=1)
        
    with st.expander("System Intelligence & Agentic Behavior", expanded=False):
        st.markdown("II. System Intelligence & Agentic Behavior"); autonomy_mode = st.selectbox("Autonomy Mode", ['Manual', 'Semi-Auto', 'Full Auto'], index=1); action_policy = st.selectbox("Action Policy", ['Require Confirmation', 'Act Immediately'], index=0); reasoning_depth = st.slider("Reasoning Depth (steps)", 1, 10, st.session_state.reasoning_depth, 1); memory_retention_window = st.slider("Memory Retention Window (days)", 1, 30, st.session_state.memory_retention_window, 1); task_planning_horizon = st.slider("Task Planning Horizon (hours)", 1, 72, st.session_state.task_planning_horizon, 24); feedback_loop_strength = st.slider("Feedback Loop Strength", 0.0, 1.0, st.session_state.feedback_loop_strength, 0.1); safety_override_threshold = st.slider("Safety Override Threshold (%)", 95.0, 100.0, st.session_state.safety_override_threshold, 0.1); agent_collaboration_mode = st.selectbox("Agent Collaboration Mode", ['Solo', 'Coordinated', 'Federated'], index=0)
        
    with st.expander("Data & Sensor Parameters", expanded=False):
        st.markdown("III. Data & Sensor Parameters"); sensor_calibration_offsets = st.text_input("Sensor Calibration Offsets", value=st.session_state.sensor_calibration_offsets); data_normalization_type = st.selectbox("Data Normalization Type", ['Z-Score', 'Min-Max', 'Robust'], index=0); outlier_removal_rule = st.selectbox("Outlier Removal Rule", ['IQR (1.5)', 'StdDev (3.0)', 'None'], index=0); missing_data_imputation = st.selectbox("Missing Data Imputation Mode", ['Mean', 'Median', 'Predictive', 'Linear', 'None'], index=2); signal_latency_tolerance = st.slider("Signal Latency Tolerance (ms)", 0, 1000, st.session_state.signal_latency_tolerance, 50); sensor_health_interval = st.slider("Sensor Health Monitoring Interval (min)", 1, 60, st.session_state.sensor_health_interval, 5); comm_protocol = st.selectbox("Communication Protocol", ['MQTT', 'Modbus', 'OPC UA', 'REST'], index=0); compression_mode = st.selectbox("Compression Mode (Edge)", ['Gzip', 'Snappy', 'None'], index=0)
        
    with st.expander("Alerting & Notification System", expanded=False):
        st.markdown("IV. Alerting & Notification System"); alert_threshold = st.multiselect("Alert Threshold Level", ['Info', 'Warning', 'Critical'], default=st.session_state.alert_threshold); alert_cooldown = st.slider("Alert Cooldown Time (min)", 0, 60, st.session_state.alert_cooldown, 10); notification_channels = st.multiselect("Notification Channels", ['Dashboard', 'Email', 'SMS', 'Teams'], default=st.session_state.notification_channels); escalation_chain = st.text_input("Escalation Chain", value=st.session_state.escalation_chain); auto_ticketing = st.toggle("Auto-Ticketing (e.g., JIRA)", value=st.session_state.auto_ticketing); viz_theme = st.selectbox("Visualization Theme", ['Dark (Cyan)', 'Light', 'High Contrast'], index=0)
        
    with st.expander("Integration & Output Parameters", expanded=False):
        st.markdown("V. Integration & Output Parameters"); api_endpoints = st.text_input("API Endpoints / Webhooks", value=st.session_state.api_endpoints); db_logging_mode = st.selectbox("Database Logging Mode", ['Raw', 'Processed', 'On-Anomaly'], index=1); edge_vs_cloud_inference = st.toggle("Run Inference on Edge", value=st.session_state.edge_vs_cloud_inference); data_retention_policy = st.slider("Data Retention Policy (days)", 30, 3650, st.session_state.data_retention_policy, 365); digital_twin_sync_interval = st.slider("Digital Twin Sync Interval (sec)", 1, 300, st.session_state.digital_twin_sync_interval, 5); external_ai_model = st.selectbox("External AI Model Connection", ['None', 'ONNX', 'TensorRT'], index=1)
        
    with st.expander("Security & Access Control", expanded=False):
        st.markdown("VI. Security & Access Control"); user_roles = st.multiselect("User Roles & Permissions", ['Admin', 'Engineer', 'Operator', 'Guest'], default=st.session_state.user_roles); model_encryption_key = st.text_input("Model Encryption Key", value=st.session_state.model_encryption_key, type="password"); audit_log_retention = st.slider("Audit Log Retention (days)", 7, 365, st.session_state.audit_log_retention, 90); auth_type = st.selectbox("Authentication Type", ['JWT', 'OAuth', 'SAML'], index=0); tamper_detection_mode = st.toggle("Data Tamper Detection Mode", value=st.session_state.tamper_detection_mode)
        
    with st.expander("Performance & Compute Parameters", expanded=False):
        st.markdown("VII. Performance & Compute Parameters"); gpu_cpu_allocation = st.slider("GPU/CPU Allocation (%)", 0, 100, st.session_state.gpu_cpu_allocation, 80); parallel_threads = st.slider("Parallel Processing Threads", 1, 16, st.session_state.parallel_threads, 8); cache_size = st.slider("Cache Size (MB)", 64, 4096, st.session_state.cache_size, 1024); latency_budget = st.slider("Latency Budget (ms)", 10, 1000, st.session_state.latency_budget, 100); failover_node_address = st.text_input("Failover Node Address", value=st.session_state.failover_node_address)
    # --- [END] NEW ADVANCED EXPANDERS ---

    st.markdown("---")

    # --- Run Simulation Button Logic ---
    if st.button("Run Scenario", use_container_width=True):
        # Store basic params
        st.session_state.current_cloud_multiplier = cloud_multiplier; st.session_state.current_load_multiplier = load_multiplier; st.session_state.current_batt_kwh = E_batt_kwh
        # Store advanced engineer params
        st.session_state.pv_degradation_rate = pv_degradation_rate; st.session_state.batt_cycle_degradation = batt_cycle_degradation; st.session_state.batt_calendar_aging = batt_calendar_aging; st.session_state.ambient_temp = ambient_temp; st.session_state.maintenance_interval = maintenance_interval; st.session_state.maintenance_effectiveness = maintenance_effectiveness; st.session_state.electricity_cost = electricity_cost; st.session_state.battery_replacement_cost = battery_replacement_cost; st.session_state.grid_buy_price = grid_buy_price; st.session_state.grid_sell_price = grid_sell_price
        # Store NEW AI/System params
        st.session_state.anomaly_confidence_level = anomaly_confidence_level; st.session_state.prediction_horizon = prediction_horizon; st.session_state.sampling_rate = sampling_rate; st.session_state.window_size = window_size; st.session_state.model_refresh_interval = model_refresh_interval; st.session_state.feature_selection = feature_selection; st.session_state.model_type = model_type; st.session_state.loss_function = loss_function; st.session_state.optimizer = optimizer; st.session_state.learning_rate = learning_rate; st.session_state.batch_size = batch_size; st.session_state.epochs = epochs; st.session_state.confidence_decay_rate = confidence_decay_rate; st.session_state.noise_filtering_strength = noise_filtering_strength; st.session_state.anomaly_detection_sensitivity = anomaly_detection_sensitivity
        st.session_state.autonomy_mode = autonomy_mode; st.session_state.action_policy = action_policy; st.session_state.reasoning_depth = reasoning_depth; st.session_state.memory_retention_window = memory_retention_window; st.session_state.task_planning_horizon = task_planning_horizon; st.session_state.feedback_loop_strength = feedback_loop_strength; st.session_state.safety_override_threshold = safety_override_threshold; st.session_state.agent_collaboration_mode = agent_collaboration_mode
        st.session_state.sensor_calibration_offsets = sensor_calibration_offsets; st.session_state.data_normalization_type = data_normalization_type; st.session_state.outlier_removal_rule = outlier_removal_rule; st.session_state.missing_data_imputation = missing_data_imputation; st.session_state.signal_latency_tolerance = signal_latency_tolerance; st.session_state.sensor_health_interval = sensor_health_interval; st.session_state.comm_protocol = comm_protocol; st.session_state.compression_mode = compression_mode
        st.session_state.alert_threshold = alert_threshold; st.session_state.alert_cooldown = alert_cooldown; st.session_state.notification_channels = notification_channels; st.session_state.escalation_chain = escalation_chain; st.session_state.auto_ticketing = auto_ticketing; st.session_state.viz_theme = viz_theme
        st.session_state.api_endpoints = api_endpoints; st.session_state.db_logging_mode = db_logging_mode; st.session_state.edge_vs_cloud_inference = edge_vs_cloud_inference; st.session_state.data_retention_policy = data_retention_policy; st.session_state.digital_twin_sync_interval = digital_twin_sync_interval; st.session_state.external_ai_model = external_ai_model
        st.session_state.user_roles = user_roles; st.session_state.model_encryption_key = model_encryption_key; st.session_state.audit_log_retention = audit_log_retention; st.session_state.auth_type = auth_type; st.session_state.tamper_detection_mode = tamper_detection_mode
        st.session_state.gpu_cpu_allocation = gpu_cpu_allocation; st.session_state.parallel_threads = parallel_threads; st.session_state.cache_size = cache_size; st.session_state.latency_budget = latency_budget; st.session_state.failover_node_address = failover_node_address

        with st.spinner("Running simulation & AI..."):
            try:
                TIMESTEPS_PER_HOUR = 4; TOTAL_TIMESTEPS = 24 * TIMESTEPS_PER_HOUR
                daily_pv_degradation = (st.session_state.pv_degradation_rate / 100.0) / 365.0
                pv_degradation_factor = 1.0 - daily_pv_degradation
                base_irradiance = simulate_irradiance(TOTAL_TIMESTEPS, cloud_multiplier); base_load = simulate_load(TOTAL_TIMESTEPS, load_multiplier)
                pv_generation_w = calculate_pv_generation(base_irradiance, A_panel, eta_panel, PR, pv_degradation_factor=pv_degradation_factor)
                results_df = run_simulation( E_batt_kwh, SOC_initial_pct, SOC_min_pct, 100.0, eta_charge, eta_discharge, pv_generation_w, base_load, TIMESTEPS_PER_HOUR, batt_cycle_degradation_pct_per_100_cycles=st.session_state.batt_cycle_degradation, batt_calendar_aging_pct_per_year=st.session_state.batt_calendar_aging, sim_days_for_aging=1, grid_buy_price=st.session_state.grid_buy_price, grid_sell_price=st.session_state.grid_sell_price )
                sensor_results_df = generate_mock_sensor_data(results_df.copy())
                if force_battery_issue: spike_time = int(TOTAL_TIMESTEPS * 0.6); sensor_results_df.loc[sensor_results_df.index[spike_time:min(spike_time+4, TOTAL_TIMESTEPS)], 'battery_temp_c'] += 20
                if force_inverter_issue: spike_time = int(TOTAL_TIMESTEPS * 0.7); sensor_results_df.loc[sensor_results_df.index[spike_time:min(spike_time+4, TOTAL_TIMESTEPS)], 'inverter_temp_c'] += 25;
                if force_inverter_issue and spike_time < len(sensor_results_df): sensor_results_df.loc[sensor_results_df.index[spike_time], 'voltage_spikes'] = 1
                if 'trained_features' not in st.session_state or not st.session_state.trained_features: raise RuntimeError("AI model features unavailable.")
                sensor_results_df = predict_anomalies(model, scaler, st.session_state.trained_features, sensor_results_df)
                suggestions, overall_health = get_maintenance_suggestions(sensor_results_df)
                results_df['health_score'] = sensor_results_df['health_score'].reindex(results_df.index).fillna(100)
                time_index = pd.date_range(start='2025-01-01', periods=TOTAL_TIMESTEPS, freq=f'{60/TIMESTEPS_PER_HOUR:.0f}min')
                results_df.index = time_index
                st.session_state.simulation_done = True; st.session_state.results_df = results_df; st.session_state.suggestions = suggestions; st.session_state.overall_health = overall_health
                st.session_state.live_pv = pv_generation_w[0] if len(pv_generation_w) > 0 else 0; st.session_state.live_load = base_load[0] if len(base_load) > 0 else 0; st.session_state.live_soc = SOC_initial_pct
                delta_t_hr = 1.0 / TIMESTEPS_PER_HOUR; total_pv_gen_kwh = (results_df['pv_generation_w'].sum() * delta_t_hr) / 1000; total_load_kwh = (results_df['load_profile_w'].sum() * delta_t_hr) / 1000; total_grid_import_kwh = (results_df.get('grid_import_w', 0).sum() * delta_t_hr) / 1000; total_grid_export_kwh = (results_df.get('grid_export_w', 0).sum() * delta_t_hr) / 1000
                total_pv_batt_to_load_kwh = ((results_df['pv_to_load_w'].sum() + results_df['batt_to_load_w'].sum()) * delta_t_hr) / 1000
                percent_self_sufficient = (total_pv_batt_to_load_kwh / total_load_kwh) * 100 if total_load_kwh > 0 else 100
                net_grid_cost = results_df.get('timestep_cost_php', 0).sum()
                baseline_cost = total_load_kwh * electricity_cost
                estimated_savings = baseline_cost - net_grid_cost
                final_effective_capacity_kwh = results_df['effective_capacity_wh'].iloc[-1] / 1000.0 if 'effective_capacity_wh' in results_df.columns and not results_df.empty else E_batt_kwh
                capacity_lost_pct = ((E_batt_kwh - final_effective_capacity_kwh) / E_batt_kwh) * 100 if E_batt_kwh > 0 else 0
                
                st.session_state.kpis = {
                    "Overall Health Score": f"{overall_health:.0f}%",
                    "Total PV Generation": f"{total_pv_gen_kwh:.2f} kWh",
                    "Total Load Demand": f"{total_load_kwh:.2f} kWh",
                    "Self-Sufficiency": f"{percent_self_sufficient:.1f}%",
                    "Net Grid Cost(+) / Revenue(-) (PHP)": f"{net_grid_cost:.2f} PHP",
                    "Estimated Savings (vs Grid) (PHP)": f"{estimated_savings:.2f} PHP",
                    "End Battery Capacity": f"{final_effective_capacity_kwh:.2f} kWh",
                    "Capacity Lost (Sim)": f"{capacity_lost_pct:.3f}%"
                 }
                st.success("Simulation Complete!")
            except Exception as e: st.error(f"Simulation Error: {e}"); st.exception(e); st.session_state.simulation_done = False
    
    # --- Scenario Save Buttons ---
    st.markdown("---"); st.header("Scenario Comparison"); save_col1, save_col2 = st.columns(2)
    with save_col1:
        if st.button("Save as Scenario A", use_container_width=True, disabled=not st.session_state.simulation_done):
            if st.session_state.simulation_done: params_A = {'cloud': st.session_state.current_cloud_multiplier, 'load': st.session_state.current_load_multiplier, 'batt': st.session_state.current_batt_kwh, 'buy': st.session_state.grid_buy_price, 'sell': st.session_state.grid_sell_price}; st.session_state.scenario_A = {'results_df': st.session_state.results_df.copy(), 'kpis': st.session_state.kpis.copy(), 'suggestions': st.session_state.suggestions[:], 'params': params_A}; st.success("Scenario A Saved!")
            else: st.warning("Run a simulation first.")
    with save_col2:
        if st.button("Save as Scenario B", use_container_width=True, disabled=not st.session_state.simulation_done):
             if st.session_state.simulation_done: params_B = {'cloud': st.session_state.current_cloud_multiplier, 'load': st.session_state.current_load_multiplier, 'batt': st.session_state.current_batt_kwh, 'buy': st.session_state.grid_buy_price, 'sell': st.session_state.grid_sell_price}; st.session_state.scenario_B = {'results_df': st.session_state.results_df.copy(), 'kpis': st.session_state.kpis.copy(), 'suggestions': st.session_state.suggestions[:], 'params': params_B}; st.success("Scenario B Saved!")
             else: st.warning("Run a simulation first.")
    if st.session_state.scenario_A: st.caption(f"A (H:{st.session_state.scenario_A['kpis'].get('Overall Health Score','?')}|Suf:{st.session_state.scenario_A['kpis'].get('Self-Sufficiency','?')}|NetCost:{st.session_state.scenario_A['kpis'].get('Net Grid Cost(+) / Revenue(-) (PHP)','?')})")
    if st.session_state.scenario_B: st.caption(f"B (H:{st.session_state.scenario_B['kpis'].get('Overall Health Score','?')}|Suf:{st.session_state.scenario_B['kpis'].get('Self-Sufficiency','?')}|NetCost:{st.session_state.scenario_B['kpis'].get('Net Grid Cost(+) / Revenue(-) (PHP)','?')})")


# --- Main App ---
st.title("PowerTwin — AI Predictive Maintenance & Energy Optimization")

# --- View Selection ---
view_options = ["Engineer View", "Executive View"]
selected_view = st.radio( "Select Dashboard View:", view_options, horizontal=True, key='selected_view' )
st.markdown("---")

# --- Conditional Display Based on View ---
if not st.session_state.simulation_done and not st.session_state.scenario_A and not st.session_state.scenario_B:
    st.info("Welcome! Configure a scenario and click 'Run Scenario' to begin.")

elif (selected_view == "Engineer View" and st.session_state.simulation_done) or \
     (selected_view == "Executive View" and st.session_state.simulation_done):
    
    # --- Extract common data needed for both views ---
    suggestions = st.session_state.suggestions; kpis = st.session_state.kpis; overall_health = st.session_state.overall_health
    health_dict = {};
    for s in suggestions: component_name = s.get('Component', '');
    if 'Battery Pack' in component_name: health_dict['Battery Pack'] = s['Health Score']
    elif 'Inverter' in component_name: health_dict['Inverter'] = s['Health Score']
    elif 'PV Array' in component_name: health_dict['PV Array'] = s['Health Score']
    batt_health = health_dict.get('Battery Pack', 'N/A'); inv_health = health_dict.get('Inverter', 'N/A'); pv_health = health_dict.get('PV Array', 'N/A')

    # --- Engineer View ---
    if selected_view == "Engineer View":
        st.header("System View (Microgrid Twin)")
        main_col1, main_col2 = st.columns([3, 1])
        with main_col1:
            tab_overview, tab_pv, tab_battery, tab_inverter = st.tabs([ "Overview", "PV Array", "Battery", "Inverter" ])
            IMAGE_HTML_TEMPLATE = '<div class="hologram-image"><img src="data:image/png;base64,{}" alt="Hologram Visualization"></div>'
            def load_and_encode_image(image_path):
                try:
                    with open(image_path, "rb") as f: img_bytes = f.read()
                    return base64.b64encode(img_bytes).decode('utf-8')
                except Exception: return None
            def display_hologram(primary_path, fallback_path):
                 img_base64 = load_and_encode_image(primary_path); fallback_base64 = None
                 if not img_base64: st.warning(f"Using fallback for {primary_path.split('/')[-1]}."); fallback_base64 = load_and_encode_image(fallback_path)
                 display_base64 = img_base64 if img_base64 else fallback_base64
                 if display_base64: st.markdown(f'<div class="hologram-container grid-background">{IMAGE_HTML_TEMPLATE.format(display_base64)}</div>', unsafe_allow_html=True)
                 else: st.error(f"Cannot load image {primary_path} or fallback {fallback_path}")
            overview_image_path = "assets/hologram_overview.png"
            with tab_overview:
                sub_col1, sub_col2 = st.columns([2, 1])
                with sub_col1:
                    st.subheader("Microgrid Schematic"); img_base64 = load_and_encode_image(overview_image_path)
                    if img_base64: st.markdown(f'<div class="hologram-container grid-background">{IMAGE_HTML_TEMPLATE.format(img_base64)}</div>', unsafe_allow_html=True)
                    else: st.error("Overview image ('assets/hologram_overview.png') not found.")
                with sub_col2:
                    st.subheader("System Status")
                    st.markdown('<div class="status-indicators grid-background">', unsafe_allow_html=True)
                    st.metric("Overall Health", kpis.get('Overall Health Score', 'N/A'))
                    st.metric("Self-Sufficiency", kpis.get('Self-Sufficiency', 'N/A'))
                    st.metric("Net Grid Cost/Revenue (PHP)", kpis.get('Net Grid Cost(+) / Revenue(-) (PHP)', 'N/A'))
                    st.markdown("---"); st.markdown("##### Active Alerts")
                    active_alerts = [s for s in suggestions if s.get("Predicted Failure", "N/A") != "N/A"]
                    if active_alerts:
                        for alert in active_alerts[:2]: st.markdown(f"<div class='alert-item'>**{alert.get('Component', '?')}:** {alert.get('Recommendation', '?')} (Est. {alert.get('Predicted Failure', '?')})</div>", unsafe_allow_html=True)
                    else: st.markdown("<div class='no-alerts'>No critical alerts.</div>", unsafe_allow_html=True)
                    st.markdown("---"); st.markdown("##### Scenario Context")
                    cloud_text = f"{(1-st.session_state.get('current_cloud_multiplier', 1.0))*100:.0f}%"; load_text = f"x{st.session_state.get('current_load_multiplier', 1.0):.2f}"; batt_text = f"{st.session_state.get('current_batt_kwh', 20.0):.1f}kWh"; temp_text = f"{st.session_state.get('ambient_temp', 25.0):.1f}°C"
                    st.markdown(f"<div class='scenario-context'>Cloud:{cloud_text}|Load:{load_text}|Batt:{batt_text}|Temp:{temp_text}|Buy: {st.session_state.grid_buy_price:.2f} PHP|Sell: {st.session_state.grid_sell_price:.2f} PHP</div>", unsafe_allow_html=True)
                    st.markdown("**Health Score Trend (24h)**")
                    health_data = st.session_state.results_df['health_score'].copy() if 'health_score' in st.session_state.results_df.columns else pd.Series(dtype='float64')
                    health_data = pd.to_numeric(health_data, errors='coerce').fillna(method='ffill').fillna(method='bfill').fillna(100)
                    if not health_data.empty: st.line_chart(health_data, height=100)
                    else: st.caption("No health data.")
                    st.markdown('</div>', unsafe_allow_html=True)
            with tab_pv:
                sub_col1, sub_col2 = st.columns([2, 1]); pv_health = health_dict.get('PV Array', 'N/A')
                with sub_col1: st.subheader("PV Array Focus"); display_hologram("assets/hologram_pv.png", overview_image_path)
                with sub_col2: st.subheader("PV Status"); st.markdown('<div class="status-indicators grid-background">', unsafe_allow_html=True); st.metric("Health Score", f"{pv_health}%"); st.metric("Generation", f"{st.session_state.live_pv:.0f} W"); st.metric("Cloud Cover Input", f"{st.session_state.current_cloud_multiplier:.2f}"); st.metric("Degradation Input", f"{st.session_state.pv_degradation_rate:.1f}%/yr"); st.markdown('</div>', unsafe_allow_html=True)
            with tab_battery:
                sub_col1, sub_col2 = st.columns([2, 1]); batt_health = health_dict.get('Battery Pack', 'N/A')
                with sub_col1: st.subheader("Battery Pack Focus"); display_hologram("assets/hologram_battery.png", overview_image_path)
                with sub_col2: st.subheader("Battery Status"); st.markdown('<div class="status-indicators grid-background">', unsafe_allow_html=True); st.metric("Health Score", f"{batt_health}%"); st.metric("State of Charge", f"{st.session_state.live_soc:.0f} %"); latest_batt_temp = st.session_state.results_df['battery_temp_c'].iloc[-1] if 'battery_temp_c' in st.session_state.results_df.columns and not st.session_state.results_df.empty else 'N/A'; st.metric("Sim Temp", f"{latest_batt_temp:.1f} °C" if isinstance(latest_batt_temp, (int, float)) else 'N/A'); st.metric("Ambient Temp Input", f"{st.session_state.ambient_temp:.1f}°C"); st.metric("End Capacity", kpis.get("End Battery Capacity", "N/A")); st.markdown('</div>', unsafe_allow_html=True)
            with tab_inverter:
                sub_col1, sub_col2 = st.columns([2, 1]); inv_health = health_dict.get('Inverter', 'N/A')
                with sub_col1: st.subheader("Inverter & Load Focus"); display_hologram("assets/hologram_inverter.png", overview_image_path)
                with sub_col2: st.subheader("Inverter Status"); st.markdown('<div class="status-indicators grid-background">', unsafe_allow_html=True); st.metric("Health Score", f"{inv_health}%"); st.metric("Load Served", f"{st.session_state.live_load:.0f} W"); latest_inv_temp = st.session_state.results_df['inverter_temp_c'].iloc[-1] if 'inverter_temp_c' in st.session_state.results_df.columns and not st.session_state.results_df.empty else 'N/A'; st.metric("Sim Temp", f"{latest_inv_temp:.1f} °C" if isinstance(latest_inv_temp, (int, float)) else 'N/A'); st.markdown('</div>', unsafe_allow_html=True)
        with main_col2: # Component Vitals column
            st.subheader("Component Vitals"); pv_health = health_dict.get('PV Array', 'N/A'); batt_health = health_dict.get('Battery Pack', 'N/A'); inv_health = health_dict.get('Inverter', 'N/A')
            st.markdown("PV Array"); st.metric("Health Score", f"{pv_health}%"); st.metric("Current Generation", f"{st.session_state.live_pv:.0f} W"); st.markdown("---")
            st.markdown("Battery Pack"); st.metric("Health Score", f"{batt_health}%"); st.metric("Current SOC", f"{st.session_state.live_soc:.0f} %"); st.markdown("---")
            st.markdown("Inverter & Load"); st.metric("Health Score", f"{inv_health}%"); st.metric("Current Load", f"{st.session_state.live_load:.0f} W")
        st.markdown("---")
        pm_col1, pm_col2 = st.columns([2, 1])
        with pm_col1: st.header("Predictive Maintenance"); suggestions_list = st.session_state.suggestions if isinstance(st.session_state.suggestions, list) else []; st.dataframe(pd.DataFrame(suggestions_list), use_container_width=True)
        with pm_col2:
            st.header("AI Assistant"); st.metric("Overall System Health", kpis.get('Overall Health Score', 'N/A')); st.metric("Self-Sufficiency", kpis.get('Self-Sufficiency', 'N/A'))
            try:
                kpis_for_pdf = {k: v.replace('₱', 'PHP') if isinstance(v, str) else v for k, v in kpis.items()}
                pdf_bytes = create_report(kpis_for_pdf, suggestions_list, overall_health)
                st.download_button( label="Generate Report (PDF)", data=pdf_bytes, file_name=f"PowerTwin_Report_{datetime.now().strftime('%Y%m%d_%H%M%S')}.pdf", mime='application/pdf', use_container_width=True)
            except Exception as e: st.error(f"Error preparing PDF download: {e}")
            st.markdown("---"); chatbot_questions = [ "Summarize the simulation results.", "What should we do this week to avoid outages?", "Explain the current health score.", "What is the biggest risk right now?",]
            user_query = st.selectbox("Ask a question:", chatbot_questions, key="engineer_chatbot_query")
            if user_query: response = get_chatbot_response(user_query, suggestions_list, kpis, overall_health); st.markdown(response)
        st.markdown("---")
        st.header("Simulation Charts")
        chart_tab1, chart_tab2, chart_tab3, chart_tab4 = st.tabs(["Power Flow (W)", "Battery SOC (%)", "AI Health Score", "Sensor Data"])
        df = st.session_state.results_df
        if df is not None and not df.empty:
            with chart_tab1:
                cols_to_plot = ['pv_generation_w', 'load_profile_w', 'grid_import_w', 'grid_export_w', 'pv_curtailed_w']
                if all(col in df.columns for col in cols_to_plot): st.line_chart(df[cols_to_plot])
                else: st.warning("Power flow data missing.")
            with chart_tab2:
                 if 'soc_percent' in df.columns: st.line_chart(df['soc_percent'])
                 else: st.warning("SOC data missing.")
                 if 'effective_capacity_wh' in df.columns: st.markdown("##### Effective Battery Capacity (kWh)"); st.line_chart(df['effective_capacity_wh'] / 1000.0, height=150)
            with chart_tab3:
                 if 'health_score' in df.columns: st.line_chart(df['health_score'])
                 else: st.warning("Health score data missing.")
            with chart_tab4:
                 cols_to_plot = ['battery_temp_c', 'inverter_temp_c']; available_cols = [col for col in cols_to_plot if col in df.columns]
                 if available_cols: st.line_chart(df[available_cols])
                 else: st.warning("Sensor data missing.")
        else: st.warning("Simulation results unavailable.")
        # --- [END] ENGINEER VIEW ---

    elif selected_view == "Executive View":
        # --- [START] EXECUTIVE VIEW ---
        st.header("Executive Summary")
        suggestions = st.session_state.suggestions; kpis = st.session_state.kpis
        health_dict = {};
        for s in suggestions: component_name = s.get('Component', '');
        if 'Battery Pack' in component_name: health_dict['Battery Pack'] = s['Health Score']
        elif 'Inverter' in component_name: health_dict['Inverter'] = s['Health Score']
        elif 'PV Array' in component_name: health_dict['PV Array'] = s['Health Score']
        batt_health = health_dict.get('Battery Pack', 'N/A'); inv_health = health_dict.get('Inverter', 'N/A'); pv_health = health_dict.get('PV Array', 'N/A')
        exec_col1, exec_col2, exec_col3, exec_col4 = st.columns(4)
        with exec_col1: st.metric("Overall System Health", kpis.get('Overall Health Score', 'N/A'))
        with exec_col2: st.metric("Self-Sufficiency", kpis.get('Self-Sufficiency', 'N/A'))
        with exec_col3: st.metric("Estimated Savings (PHP)", kpis.get('Estimated Savings (vs Grid) (PHP)', 'N/A'), help="Savings vs. baseline (100% grid import).")
        with exec_col4: active_alerts = [s for s in suggestions if s.get("Predicted Failure", "N/A") != "N/A"]; st.metric("Critical Alerts", len(active_alerts))
        st.markdown("---")
        exec_col_a, exec_col_b = st.columns([1, 1])
        with exec_col_a:
            st.subheader("Component Health Status")
            st.markdown('<div class="status-indicators grid-background">', unsafe_allow_html=True)
            st.metric("PV Array Health", f"{pv_health}%")
            st.metric("Battery Pack Health", f"{batt_health}%")
            st.metric("Inverter Health", f"{inv_health}%")
            st.markdown('</div>', unsafe_allow_html=True)
        with exec_col_b:
            st.subheader("Critical Alerts Summary")
            st.markdown('<div class="status-indicators grid-background">', unsafe_allow_html=True)
            if active_alerts:
                for alert in active_alerts[:3]: st.markdown(f"<div class='alert-item'>**{alert.get('Component', '?')}:** Failure predicted in {alert.get('Predicted Failure', '?')}. {alert.get('Recommendation', '')}</div>", unsafe_allow_html=True)
            else: st.markdown("<div class='no-alerts'>All components operating within safe parameters.</div>", unsafe_allow_html=True)
            st.markdown('</div>', unsafe_allow_html=True)
        st.markdown("---")
        st.subheader("Energy Overview (24h)")
        df = st.session_state.results_df
        if df is not None and not df.empty:
            cols_to_plot = ['pv_generation_w', 'load_profile_w', 'grid_import_w', 'grid_export_w']
            if all(col in df.columns for col in cols_to_plot): st.area_chart(df[cols_to_plot])
            else: st.warning("Energy data columns not available.")
        else: st.warning("Simulation results unavailable.")
    # --- [END] EXECUTIVE VIEW ---

# --- SCENARIO COMPARISON Section ---
if st.session_state.scenario_A and st.session_state.scenario_B:
    st.markdown("---"); st.header("Scenario Comparison")
    comp_col1, comp_col2 = st.columns(2); scenario_a = st.session_state.scenario_A; scenario_b = st.session_state.scenario_B
    with comp_col1:
        st.subheader("Scenario A"); st.markdown('<div class="status-indicators grid-background">', unsafe_allow_html=True)
        st.caption(f"C:{100-scenario_a['params']['cloud']*100:.0f}%|L:x{scenario_a['params']['load']:.1f}|B:{scenario_a['params']['batt']:.0f}kWh|Buy: {scenario_a['params']['buy']:.2f} PHP|Sell: {scenario_a['params']['sell']:.2f} PHP")
        for key, value in scenario_a['kpis'].items(): st.metric(label=key.replace(" (PHP)", ""), value=value)
        st.markdown('</div>', unsafe_allow_html=True)
    with comp_col2:
        st.subheader("Scenario B"); st.markdown('<div class="status-indicators grid-background">', unsafe_allow_html=True)
        st.caption(f"C:{100-scenario_b['params']['cloud']*100:.0f}%|L:x{scenario_b['params']['load']:.1f}|B:{scenario_b['params']['batt']:.0f}kWh|Buy: {scenario_b['params']['buy']:.2f} PHP|Sell: {scenario_b['params']['sell']:.2f} PHP")
        for key, value in scenario_b['kpis'].items():
            delta_val = None; delta_color = "normal"
            try:
                def clean_value(v_str):
                    s = str(v_str).split(" ")[0]
                    s = s.replace('%','').replace('₱','').replace('kWh','').strip()
                    return float(s)
                val_a = clean_value(scenario_a['kpis'].get(key, '0')); val_b = clean_value(value)
                if isinstance(val_a, (int, float)) and isinstance(val_b, (int, float)):
                     delta_val = val_b - val_a
                     if delta_val != 0:
                          if key in ["Overall Health Score", "Self-Sufficiency", "End Battery Capacity", "Estimated Savings (vs Grid) (PHP)"] : delta_color = "normal" if delta_val > 0 else "inverse"
                          elif key in ["Net Grid Cost(+) / Revenue(-) (PHP)", "Capacity Lost (Sim)"] : delta_color = "inverse" if delta_val > 0 else "normal"
            except Exception: delta_val = None
            st.metric(label=key.replace(" (PHP)", ""), value=value, delta=f"{delta_val:+.2f}" if delta_val is not None and delta_val != 0 else None, delta_color=delta_color)
        st.markdown('</div>', unsafe_allow_html=True)
    st.subheader("Comparative Charts"); df_a = scenario_a['results_df']; df_b = scenario_b['results_df']
    if 'soc_percent' in df_a.columns and 'soc_percent' in df_b.columns: soc_comp_df = pd.DataFrame({'Scenario A SOC %': df_a['soc_percent'], 'Scenario B SOC %': df_b['soc_percent']}); st.line_chart(soc_comp_df, height=200)
    else: st.warning("SOC data missing for comparison.")
    if 'health_score' in df_a.columns and 'health_score' in df_b.columns: health_comp_df = pd.DataFrame({'Scenario A Health': df_a['health_score'], 'Scenario B Health': df_b['health_score']}); st.line_chart(health_comp_df, height=200)
    else: st.warning("Health Score data missing for comparison.")
    if 'timestep_cost_php' in df_a.columns and 'timestep_cost_php' in df_b.columns:
        cost_comp_df = pd.DataFrame({ 'Scenario A Cost/Rev (PHP)': df_a['timestep_cost_php'].cumsum(), 'Scenario B Cost/Rev (PHP)': df_b['timestep_cost_php'].cumsum() }); st.line_chart(cost_comp_df, height=200)
    else: st.warning("Cost data missing for comparison.")
    if 'effective_capacity_wh' in df_a.columns and 'effective_capacity_wh' in df_b.columns:
        cap_comp_df = pd.DataFrame({ 'Scenario A Eff. Cap (kWh)': df_a['effective_capacity_wh'] / 1000.0, 'Scenario B Eff. Cap (kWh)': df_b['effective_capacity_wh'] / 1000.0 }); st.line_chart(cap_comp_df, height=200)
    else: st.warning("Effective capacity data missing for comparison.")

elif not st.session_state.simulation_done and (st.session_state.scenario_A or st.session_state.scenario_B):
     st.info("Run a new simulation or save both Scenario A and Scenario B to enable comparison.")