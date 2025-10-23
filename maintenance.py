# maintenance.py
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import IsolationForest
import numpy as np
# --- NO MORE "from maintenance import ..." HERE ---

SENSOR_FEATURES = ['battery_temp_c', 'inverter_temp_c', 'voltage_spikes', 'vibration_hz']

def train_anomaly_model(healthy_data: pd.DataFrame):
    """
    Trains an Isolation Forest model on 'healthy' data.
    Returns the model, scaler, and the list of features used for training.
    """
    scaler = StandardScaler()
    # Ensure all sensor features exist before trying to scale
    features_present = [f for f in SENSOR_FEATURES if f in healthy_data.columns]
    if not features_present:
        raise ValueError("Healthy data does not contain any sensor features for training.")

    X_train = healthy_data[features_present]
    # Add check for empty training data
    if X_train.empty:
        raise ValueError("Training data (X_train) is empty after feature selection.")
    # Add check for non-numeric data before fitting
    if not X_train.apply(pd.to_numeric, errors='coerce').notna().all().all():
         raise ValueError("Training data contains non-numeric values.")

    X_train_scaled = scaler.fit_transform(X_train)

    model = IsolationForest(contamination=0.01, random_state=42)
    model.fit(X_train_scaled)

    print("✅ AI Maintenance Model Trained.")

    # Return 3 values: model, scaler, and the features used
    return model, scaler, features_present

def predict_anomalies(model: IsolationForest, scaler: StandardScaler, trained_features: list, new_data: pd.DataFrame):
    """
    Predicts anomalies on new data using the features the model was trained on.
    """
    # Check if new data has the required features
    missing_features = [f for f in trained_features if f not in new_data.columns]
    if missing_features:
        raise ValueError(f"New data is missing required features: {missing_features}. Columns available: {new_data.columns.tolist()}")

    X_new = new_data[trained_features]

    # --- ADDED CHECKS ---
    if X_new.empty:
        print("⚠️ Warning: X_new DataFrame is empty before scaling. Check data generation.")
        # Decide how to handle: raise error or return default scores?
        # Option 1: Raise error
        # raise ValueError("X_new DataFrame is empty before scaling.")
        # Option 2: Return default high health score
        new_data['health_score'] = 100.0
        new_data['anomaly_score'] = 0.5 # Example neutral score
        return new_data

    # Check for non-numeric types that might cause issues
    non_numeric_cols = X_new.select_dtypes(exclude=np.number).columns
    if not non_numeric_cols.empty:
        print(f"⚠️ Warning: Non-numeric columns found in X_new before scaling: {non_numeric_cols.tolist()}")
        # Attempt to convert or raise error
        try:
            X_new = X_new.astype(float) # Try converting all to float
        except ValueError as e:
            raise ValueError(f"Could not convert columns {non_numeric_cols.tolist()} to numeric for scaling: {e}")

    # Check for NaN/Inf values after potential conversion
    if not np.all(np.isfinite(X_new)):
        print("⚠️ Warning: NaN or Inf values found in X_new before scaling. Imputing with mean.")
        # Simple imputation with mean - consider more sophisticated methods if needed
        from sklearn.impute import SimpleImputer
        imputer = SimpleImputer(strategy='mean')
        X_new = pd.DataFrame(imputer.fit_transform(X_new), columns=X_new.columns, index=X_new.index)
        if not np.all(np.isfinite(X_new)): # Check again after imputation
             raise ValueError("NaN or Inf values still present after imputation.")


    # --- END ADDED CHECKS ---

    # Now, proceed with scaling and prediction
    try:
        X_new_scaled = scaler.transform(X_new)
    except ValueError as e:
         print("--- Error during scaler.transform ---")
         print("X_new shape:", X_new.shape)
         print("X_new dtypes:\n", X_new.dtypes)
         print("X_new head:\n", X_new.head())
         print("NaN check:", X_new.isna().sum().sum())
         print("Inf check:", np.isinf(X_new).sum().sum())
         raise e # Re-raise the original error after printing info


    anomaly_scores_raw = model.decision_function(X_new_scaled)

    # Normalize to 0-100 health score
    health_score = 100 / (1 + np.exp(-anomaly_scores_raw * 5))

    new_data['health_score'] = health_score
    new_data['anomaly_score'] = anomaly_scores_raw

    return new_data

# --- get_maintenance_suggestions function (remains the same as previous correct version) ---
def get_maintenance_suggestions(df_with_health: pd.DataFrame):
    """
    Generates a list of maintenance suggestions based on simple rules.
    """
    if df_with_health.empty or 'health_score' not in df_with_health.columns:
        # Handle cases where simulation might have failed or health score wasn't calculated
        avg_health = 100.0
        min_health_row = pd.Series(dtype='float64') # Empty series with a default dtype
    else:
        # Ensure health_score is numeric before calculating mean or idxmin
        df_with_health['health_score'] = pd.to_numeric(df_with_health['health_score'], errors='coerce')
        df_with_health.dropna(subset=['health_score'], inplace=True) # Drop rows where health score became NaN
        if df_with_health.empty: # Check if empty after dropping NaNs
             avg_health = 100.0
             min_health_row = pd.Series(dtype='float64')
        else:
             avg_health = df_with_health['health_score'].mean()
             min_health_idx = df_with_health['health_score'].idxmin()
             min_health_row = df_with_health.loc[min_health_idx]

    # --- Default values ---
    anomaly_component = "Unknown"
    anomaly_issue = "No critical issues detected."
    anomaly_recommendation = "All systems nominal."
    anomaly_predicted_failure_window = "N/A"

    # --- Anomaly Rules (only apply if min_health_row is not empty) ---
    if not min_health_row.empty:
        health_score_val = min_health_row.get('health_score', 100) # Get health score safely

        # Rule 1: Battery Overheating
        if min_health_row.get('battery_temp_c', 0) > 40 and health_score_val < 50:
            anomaly_component = "Battery Pack"
            anomaly_issue = f"Anomaly detected: Peak temp ({min_health_row.get('battery_temp_c', 0):.1f}°C) with low health score ({health_score_val:.0f})."
            anomaly_recommendation = "Inspect battery cooling system and check for high discharge rates."
            anomaly_predicted_failure_window = "3-5 days"

        # Rule 2: Inverter Overheating
        elif min_health_row.get('inverter_temp_c', 0) > 45 and health_score_val < 50:
            anomaly_component = "Inverter"
            anomaly_issue = f"Anomaly detected: Peak temp ({min_health_row.get('inverter_temp_c', 0):.1f}°C) with low health score ({health_score_val:.0f})."
            anomaly_recommendation = "Check inverter ventilation and ambient temperature. Verify load."
            anomaly_predicted_failure_window = "2-4 days"

        # Rule 3: Voltage Spikes
        elif min_health_row.get('voltage_spikes', 0) > 0 and health_score_val < 30:
            anomaly_component = "Inverter" # Assume spike relates to inverter/grid interface
            anomaly_issue = f"Anomaly detected: High voltage spike detected with critical health score ({health_score_val:.0f})."
            anomaly_recommendation = "Inspect inverter output and grid connection for instability."
            anomaly_predicted_failure_window = "1-2 days"

        # Rule 4: General Low Health
        elif health_score_val < 50:
            # Try to attribute based on slightly elevated temps if possible
            if min_health_row.get('inverter_temp_c', 0) > 40:
                anomaly_component = "Inverter"
            elif min_health_row.get('battery_temp_c', 0) > 35:
                anomaly_component = "Battery Pack"
            else:
                 anomaly_component = "General System" # If no specific sensor is high
            anomaly_issue = f"System health low ({health_score_val:.0f}) without obvious high temp/spike."
            anomaly_recommendation = "Run full system diagnostics. Check all sensor feeds."
            anomaly_predicted_failure_window = "1-2 weeks"


    # --- Calculate component-specific average health scores ---
    # Calculate safely, providing default if column doesn't exist or df is empty
    batt_health_score = df_with_health[df_with_health['battery_temp_c'] > 35]['health_score'].mean() if 'battery_temp_c' in df_with_health.columns and not df_with_health.empty and not df_with_health[df_with_health['battery_temp_c'] > 35].empty else 98.0
    inv_health_score = df_with_health[df_with_health['inverter_temp_c'] > 40]['health_score'].mean() if 'inverter_temp_c' in df_with_health.columns and not df_with_health.empty and not df_with_health[df_with_health['inverter_temp_c'] > 40].empty else 95.0
    # PV health is typically estimated differently, using a default for now
    pv_health_score = 92.0 # Placeholder value

    # --- Create the list of suggestions ---
    demo_suggestions = [
        {
            "Component": "Battery Pack",
            "Health Score": f"{batt_health_score:.0f}",
            "Issue": "Nominal",
            "Recommendation": "None",
            "Predicted Failure": "N/A"
        },
        {
            "Component": "Inverter",
            "Health Score": f"{inv_health_score:.0f}",
            "Issue": "Nominal",
            "Recommendation": "None",
            "Predicted Failure": "N/A"
        },
        {
            "Component": "PV Array (Sub-string 3)",
            "Health Score": f"{pv_health_score:.0f}",
            "Issue": "Slight degradation",
            "Recommendation": "Schedule cleaning",
            "Predicted Failure": "N/A"
        }
    ]

    # --- Override with anomaly if found ---
    if anomaly_component != "Unknown":
        # Find the right component in the list to replace based on the detected anomaly
        replaced = False
        for i, item in enumerate(demo_suggestions):
            # Use 'in' for flexibility (e.g., "Inverter" matches "Inverter")
            if anomaly_component in item["Component"]:
                demo_suggestions[i] = {
                    "Component": anomaly_component, # Use the specific component name from rule
                    "Health Score": f"{min_health_row.get('health_score', 0):.0f}" if not min_health_row.empty else 'ERR',
                    "Issue": anomaly_issue,
                    "Recommendation": anomaly_recommendation,
                    "Predicted Failure": anomaly_predicted_failure_window
                }
                replaced = True
                break # Stop after replacing
        # Fallback if component name didn't match exactly (e.g., 'General System')
        if not replaced and demo_suggestions:
             demo_suggestions[0] = { # Replace the first item as a fallback
                    "Component": anomaly_component,
                    "Health Score": f"{min_health_row.get('health_score', 0):.0f}" if not min_health_row.empty else 'ERR',
                    "Issue": anomaly_issue,
                    "Recommendation": anomaly_recommendation,
                    "Predicted Failure": anomaly_predicted_failure_window
                }


    # Return the average health score for the entire period
    # Ensure avg_health is calculated correctly even if df was initially empty
    if df_with_health.empty or 'health_score' not in df_with_health.columns or df_with_health['health_score'].isnull().all():
        calculated_avg_health = 100.0
    else:
        calculated_avg_health = df_with_health['health_score'].mean()

    return demo_suggestions, calculated_avg_health