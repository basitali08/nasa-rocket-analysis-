import numpy as np
import pandas as pd
import os

np.random.seed(42)

def generate_rocket_data(n_samples=5000):
    engine_temperature = np.random.uniform(300, 3500, n_samples)
    vibration_level = np.random.uniform(0, 100, n_samples)
    fuel_pressure = np.random.uniform(50, 300, n_samples)
    wind_speed = np.random.uniform(0, 80, n_samples)
    humidity = np.random.uniform(0, 100, n_samples)
    oxidizer_ratio = np.random.uniform(1.0, 3.0, n_samples)
    chamber_pressure = np.random.uniform(50, 200, n_samples)
    thrust_level = np.random.uniform(50, 120, n_samples)
    fuel_type = np.random.choice(['RP1', 'LH2', 'Methane', 'Hydrazine'], n_samples)
    mission_duration = np.random.uniform(100, 1000, n_samples)
    telemetry_error_rate = np.random.uniform(0, 15, n_samples)
    structural_vibration = np.random.uniform(0, 50, n_samples)
    stage_separation_raw = np.random.uniform(0, 1, n_samples)
    stage_separation_success = (stage_separation_raw > 0.15).astype(int)
    stage_separation_success = np.where(
        np.random.random(n_samples) < 0.05,
        1 - stage_separation_success,
        stage_separation_success
    )
    g_force_max = np.random.uniform(3, 10, n_samples)
    fuel_consumption_rate = np.random.uniform(50, 500, n_samples)

    norm_temp = 1 - np.abs(engine_temperature - 1800) / 1600
    norm_vibration = 1 - vibration_level / 100
    norm_fuel_pressure = 1 - np.abs(fuel_pressure - 175) / 125
    norm_wind = 1 - wind_speed / 80
    norm_humidity = 1 - humidity / 100
    norm_oxidizer = 1 - np.abs(oxidizer_ratio - 2.0) / 1.0
    norm_chamber = 1 - np.abs(chamber_pressure - 125) / 75
    norm_thrust = thrust_level / 120
    norm_duration = 1 - mission_duration / 1000
    norm_telemetry = 1 - telemetry_error_rate / 15
    norm_structural = 1 - structural_vibration / 50
    norm_g_force = 1 - np.abs(g_force_max - 6.5) / 3.5
    norm_fuel_consumption = 1 - np.abs(fuel_consumption_rate - 275) / 225

    fuel_bonus = np.where(fuel_type == 'RP1', 0.8,
                 np.where(fuel_type == 'LH2', 1.5,
                 np.where(fuel_type == 'Methane', 1.2,
                 np.where(fuel_type == 'Hydrazine', 1.0, 1.0))))

    logit = (
        + 4.0 * norm_temp
        + 3.0 * norm_vibration
        + 2.5 * norm_fuel_pressure
        + 2.0 * norm_wind
        + 1.0 * norm_humidity
        + 2.5 * norm_oxidizer
        + 2.0 * norm_chamber
        + 3.0 * norm_thrust
        + 1.5 * norm_duration
        + 3.5 * norm_telemetry
        + 2.5 * norm_structural
        + 1.5 * stage_separation_success
        + 1.5 * norm_g_force
        + 1.0 * norm_fuel_consumption
        + 0.5 * (fuel_bonus - 1.0) * 3
        + 1.0 * norm_temp * norm_thrust
        + 1.0 * norm_vibration * norm_structural
        + 0.5 * norm_fuel_pressure * norm_chamber
        + 0.5 * norm_telemetry * norm_duration
        - 10.0
    )

    prob_success = 1 / (1 + np.exp(-logit))
    launch_success = (prob_success > 0.5).astype(int)

    desired_pos = 0.40
    current_pos = launch_success.mean()
    if current_pos != desired_pos:
        threshold = np.percentile(prob_success, (1 - desired_pos) * 100)
        launch_success = (prob_success > threshold).astype(int)

    fuel_type_map = {'RP1': 0, 'LH2': 1, 'Methane': 2, 'Hydrazine': 3}
    fuel_type_encoded = np.array([fuel_type_map[ft] for ft in fuel_type])

    df = pd.DataFrame({
        'engine_temperature_K': engine_temperature.round(2),
        'vibration_level_Hz': vibration_level.round(2),
        'fuel_pressure_bar': fuel_pressure.round(2),
        'wind_speed_mph': wind_speed.round(2),
        'humidity_pct': humidity.round(2),
        'oxidizer_ratio': oxidizer_ratio.round(4),
        'chamber_pressure_bar': chamber_pressure.round(2),
        'thrust_level_pct': thrust_level.round(2),
        'fuel_type': fuel_type,
        'mission_duration_min': mission_duration.round(2),
        'telemetry_error_rate_pct': telemetry_error_rate.round(2),
        'structural_vibration_Hz': structural_vibration.round(2),
        'stage_separation_success': stage_separation_success,
        'g_force_max_G': g_force_max.round(2),
        'fuel_consumption_rate_kgs': fuel_consumption_rate.round(2),
        'launch_success': launch_success,
    })

    return df

df = generate_rocket_data(5000)

os.makedirs('data', exist_ok=True)
df.to_csv('data/rocket_launch_data.csv', index=False)

print(f"Dataset shape: {df.shape}")
print(f"Successful launches: {df['launch_success'].sum()} / {len(df)} ({df['launch_success'].mean()*100:.1f}%)")
print(f"Mean fuel consumption rate: {df['fuel_consumption_rate_kgs'].mean():.2f}")
print(f"Sample data:\n{df.head()}")
print("\nMissing values:\n", df.isnull().sum())
