# simulation.py
import numpy as np
import pandas as pd

def simulate_irradiance(timesteps, cloud_multiplier=1.0):
    """
    Simulates irradiance (G(t)) for a 24-hour period.
    """
    day_start = int(timesteps * 0.25); day_end = int(timesteps * 0.75)
    daylight_steps = day_end - day_start
    irradiance = np.zeros(timesteps)
    if daylight_steps > 0:
        sine_wave = np.sin(np.linspace(0, np.pi, daylight_steps))
        irradiance[day_start:day_end] = sine_wave * 1000
    irradiance *= cloud_multiplier
    irradiance += np.random.normal(0, 15, timesteps)
    irradiance[irradiance < 0] = 0
    return irradiance

def calculate_pv_generation(irradiance, A_panel, eta_panel, PR, pv_degradation_factor=1.0):
    """
    Calculates PV generation based on irradiance and degradation factor.
    """
    effective_PR = PR * pv_degradation_factor
    P_pv = irradiance * A_panel * eta_panel * effective_PR
    return P_pv

def simulate_load(timesteps, load_multiplier=1.0):
    """
    Simulates a typical load profile (L(t)) for 24 hours.
    """
    load = np.full(timesteps, 100.0)
    morning_start = int(timesteps * (7/24)); morning_end = int(timesteps * (9/24))
    if morning_end > morning_start: load[morning_start:morning_end] += np.hanning(morning_end - morning_start) * 400
    evening_start = int(timesteps * (18/24)); evening_end = int(timesteps * (21/24))
    if evening_end > evening_start: load[evening_start:evening_end] += np.hanning(evening_end - evening_start) * 600
    load *= load_multiplier
    load += np.random.normal(0, 20, timesteps)
    load[load < 0] = 0
    return load

# --- UPDATED run_simulation Function ---
def run_simulation(E_batt_kwh, SOC_initial_pct, SOC_min_pct, SOC_max_pct, eta_charge, eta_discharge,
                     pv_generation_w, load_profile_w, timesteps_per_hour,
                     # Degradation Parameters
                     batt_cycle_degradation_pct_per_100_cycles=0.2,
                     batt_calendar_aging_pct_per_year=2.0,
                     sim_days_for_aging=1,
                     # Grid Price Parameters
                     grid_buy_price=10.0, # PHP/kWh
                     grid_sell_price=4.0  # PHP/kWh
                    ):
    """
    Runs dispatch logic with degradation and basic grid interaction based on prices.
    Strategy: Prioritize self-consumption (PV->Load, Batt->Load, PV->Batt).
              Buy from grid if deficit remains.
              Sell excess PV to grid if sell price > 0 after Batt is full.
    """
    E_batt_wh_nominal = E_batt_kwh * 1000
    if E_batt_wh_nominal <= 0: E_batt_wh_nominal = 1 # Avoid division by zero

    daily_aging_factor = (batt_calendar_aging_pct_per_year / 100.0) / 365.0 if batt_calendar_aging_pct_per_year >= 0 else 0
    calendar_degradation_factor = max(0, 1.0 - (daily_aging_factor * sim_days_for_aging))
    E_batt_wh_start_effective = E_batt_wh_nominal * calendar_degradation_factor

    current_energy_wh = E_batt_wh_start_effective * (SOC_initial_pct / 100.0)
    delta_t_hr = 1.0 / timesteps_per_hour
    num_timesteps = len(pv_generation_w)
    total_energy_cycled_wh = 0.0

    # Arrays for results
    soc_percent = np.zeros(num_timesteps); pv_to_load_w = np.zeros(num_timesteps)
    batt_to_load_w = np.zeros(num_timesteps); pv_to_batt_w = np.zeros(num_timesteps)
    pv_curtailed_w = np.zeros(num_timesteps); effective_capacity_wh = np.zeros(num_timesteps)
    grid_import_w = np.zeros(num_timesteps); grid_export_w = np.zeros(num_timesteps)
    timestep_cost = np.zeros(num_timesteps)

    for t in range(num_timesteps):
        # --- Apply Cycle Degradation ---
        equivalent_cycles = total_energy_cycled_wh / (2 * E_batt_wh_nominal)
        cycle_deg_rate = batt_cycle_degradation_pct_per_100_cycles / 100.0 if batt_cycle_degradation_pct_per_100_cycles >= 0 else 0
        cycle_degradation_factor = max(0, 1.0 - (equivalent_cycles / 100.0) * cycle_deg_rate)
        E_batt_wh_current_effective = E_batt_wh_start_effective * cycle_degradation_factor
        effective_capacity_wh[t] = E_batt_wh_current_effective

        SOC_min_wh_current = E_batt_wh_current_effective * (SOC_min_pct / 100.0)
        SOC_max_wh_current = E_batt_wh_current_effective * (SOC_max_pct / 100.0)
        current_energy_wh = max(SOC_min_wh_current, min(current_energy_wh, SOC_max_wh_current))

        pv_w = pv_generation_w[t]
        load_w = load_profile_w[t]

        # --- Dispatch Logic ---
        # 1. PV meets Load directly
        pv_to_load = min(pv_w, load_w)
        remaining_load = load_w - pv_to_load
        remaining_pv = pv_w - pv_to_load

        batt_to_load = 0; pv_to_batt = 0; pv_curtailed = 0; grid_imp = 0; grid_exp = 0
        energy_charged_wh_step = 0; energy_discharged_wh_step = 0; cost_step = 0

        if remaining_load > 0:
            # 2. Deficit: Discharge Battery
            energy_available = current_energy_wh - SOC_min_wh_current
            power_available = max(0, (energy_available / delta_t_hr) * eta_discharge)
            batt_to_load = min(remaining_load, power_available)
            energy_discharged_wh_step = (batt_to_load / eta_discharge) * delta_t_hr if eta_discharge > 0 else 0
            current_energy_wh -= energy_discharged_wh_step
            load_after_batt = remaining_load - batt_to_load

            # 3. Still Deficit: Import from Grid
            if load_after_batt > 0:
                grid_imp = load_after_batt
                energy_imported_kwh = (grid_imp * delta_t_hr) / 1000.0
                cost_step = energy_imported_kwh * grid_buy_price # Cost (+)
            else: grid_imp = 0

            pv_to_batt = 0; pv_curtailed = 0; grid_exp = 0 # No excess PV

        elif remaining_pv > 0:
            # 4. Surplus: Charge Battery
            space_available = SOC_max_wh_current - current_energy_wh
            power_absorbable = max(0, (space_available / delta_t_hr) / eta_charge) if eta_charge > 0 else 0
            pv_to_batt = min(remaining_pv, power_absorbable)
            energy_charged_wh_step = (pv_to_batt * eta_charge) * delta_t_hr
            current_energy_wh += energy_charged_wh_step
            pv_after_batt = remaining_pv - pv_to_batt

            # 5. Still Surplus: Export to Grid (if profitable)
            if pv_after_batt > 0 and grid_sell_price > 0:
                grid_exp = pv_after_batt
                energy_exported_kwh = (grid_exp * delta_t_hr) / 1000.0
                cost_step = -(energy_exported_kwh * grid_sell_price) # Revenue (-)
                pv_curtailed = 0
            # 6. Otherwise, Curtail
            elif pv_after_batt > 0:
                pv_curtailed = pv_after_batt
                grid_exp = 0
            else: grid_exp = 0; pv_curtailed = 0

            batt_to_load = 0; grid_imp = 0 # No deficit

        # Store results
        pv_to_load_w[t] = pv_to_load; batt_to_load_w[t] = batt_to_load
        pv_to_batt_w[t] = pv_to_batt; grid_import_w[t] = grid_imp
        grid_export_w[t] = grid_exp; pv_curtailed_w[t] = pv_curtailed
        timestep_cost[t] = cost_step

        # Update energy cycled
        total_energy_cycled_wh += energy_charged_wh_step + energy_discharged_wh_step

        # Enforce bounds & calculate SOC
        current_energy_wh = max(SOC_min_wh_current, min(SOC_max_wh_current, current_energy_wh))
        soc_percent[t] = (current_energy_wh / E_batt_wh_current_effective) * 100.0 if E_batt_wh_current_effective > 0 else 0

    results = pd.DataFrame({
        'pv_generation_w': pv_generation_w, 'load_profile_w': load_profile_w,
        'pv_to_load_w': pv_to_load_w, 'batt_to_load_w': batt_to_load_w,
        'pv_to_batt_w': pv_to_batt_w, 'grid_import_w': grid_import_w,
        'grid_export_w': grid_export_w, 'pv_curtailed_w': pv_curtailed_w,
        'soc_percent': soc_percent, 'effective_capacity_wh': effective_capacity_wh,
        'timestep_cost_php': timestep_cost
    })
    return results

# --- generate_mock_sensor_data (Remains the same) ---
def generate_mock_sensor_data(results_df):
    timesteps = len(results_df)
    batt_power_flow = np.abs(results_df['pv_to_batt_w'] - results_df['batt_to_load_w'])
    max_batt_flow = batt_power_flow.max()
    temp_variation_batt = (batt_power_flow / (max_batt_flow + 1e-6)) * 15 if max_batt_flow > 0 else 0
    results_df['battery_temp_c'] = 25.0 + temp_variation_batt + np.random.normal(0, 0.5, timesteps)
    inverter_power_flow = results_df['pv_to_load_w'] + results_df['batt_to_load_w'] + results_df['grid_export_w'] # Include export flow
    max_inv_flow = inverter_power_flow.max()
    temp_variation_inv = (inverter_power_flow / (max_inv_flow + 1e-6)) * 20 if max_inv_flow > 0 else 0
    results_df['inverter_temp_c'] = 30.0 + temp_variation_inv + np.random.normal(0, 0.5, timesteps)
    max_pv_gen = results_df['pv_generation_w'].max(); max_load = results_df['load_profile_w'].max()
    high_pv_prob = (results_df['pv_generation_w'] / (max_pv_gen + 1e-6)) * 0.05 if max_pv_gen > 0 else 0
    high_load_prob = (results_df['load_profile_w'] / (max_load + 1e-6)) * 0.05 if max_load > 0 else 0
    combined_prob = high_pv_prob + high_load_prob + (results_df.get('grid_import_w', 0) > 0)*0.02 # Use .get for safety
    spikes = (np.random.rand(timesteps) < combined_prob).astype(int)
    if timesteps >= 5: spikes[np.random.choice(timesteps, min(5, timesteps), replace=False)] = 1
    results_df['voltage_spikes'] = spikes
    vibration = np.random.normal(0.1, 0.05, timesteps)
    if timesteps >= 3: vibration[np.random.choice(timesteps, min(3, timesteps), replace=False)] = np.random.uniform(0.5, 1.0, min(3, timesteps))
    results_df['vibration_hz'] = np.clip(vibration, 0, None)
    return results_df