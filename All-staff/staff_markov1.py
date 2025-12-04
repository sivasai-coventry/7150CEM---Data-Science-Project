import warnings
from io import StringIO
import os

import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import numpy as np
import pandas as pd
import seaborn as sns
import tensorflow as tf
from scipy.linalg import eig
from sklearn.metrics import mean_squared_error
from sklearn.preprocessing import MinMaxScaler
from keras.models import Sequential
from keras.layers import LSTM, Dense, Dropout

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

path1 = os.path.join(BASE_DIR, "All staff data sets", "Staff_Data_V1.xlsx")
file_name = os.path.join(BASE_DIR, "All staff data sets", "Staff_type_data_full.xlsx")
file_namer = os.path.join(BASE_DIR, "All staff data sets", "Regiona_staff_data1.xlsx")
file_nhs_expenditure = os.path.join(BASE_DIR, "All staff data sets", "NHS_Expenditure.xlsx")


# markov model

df = pd.read_excel(file_name)
df.rename(columns={'Unnamed: 0': 'Staff_Type'}, inplace=True)

# Remove the summary columns and take dates
cols_to_drop = ['Latest Monthly Change', 'Latest Monthly Change (%)', 'Annual Change', 'Annual Change (%)']
df.drop(columns=[c for c in cols_to_drop if c in df.columns], inplace=True)

id_vars = ['Staff_Type']
val_vars = [c for c in df.columns if c not in id_vars]
df_long = pd.melt(df, id_vars=id_vars, value_vars=val_vars, var_name='Date', value_name='Headcount')

# Convert Date column to standard datetime format
df_long['Date'] = pd.to_datetime(df_long['Date'], errors='coerce')
df_long['Year'] = df_long['Date'].dt.year
df_yearly = df_long.sort_values('Date').groupby(['Staff_Type', 'Year']).last().reset_index()
df_yearly = df_yearly.drop(columns=['Date'])  # We only need Year now

ASSUMED_TURNOVER_RATE = 0.1


def calculate_markov_flows(sub_df, turnover_rate):
    sub_df = sub_df.sort_values('Year').copy()
    sub_df['Prev_Headcount'] = sub_df['Headcount'].shift(1)
    sub_df['Flow_Left'] = sub_df['Prev_Headcount'] * turnover_rate
    sub_df['Flow_Retained'] = sub_df['Prev_Headcount'] - sub_df['Flow_Left']
    sub_df['Flow_New'] = sub_df['Headcount'] - sub_df['Flow_Retained']

    mask_negative = sub_df['Flow_New'] < 0
    if mask_negative.any():
        adjustment = sub_df.loc[mask_negative, 'Flow_New'].abs()
        sub_df.loc[mask_negative, 'Flow_Left'] += adjustment
        sub_df.loc[mask_negative, 'Flow_Retained'] -= adjustment
        sub_df.loc[mask_negative, 'Flow_New'] = 0

    sub_df['Prob_Retain'] = sub_df['Flow_Retained'] / sub_df['Prev_Headcount']
    sub_df['Prob_Left'] = sub_df['Flow_Left'] / sub_df['Prev_Headcount']
    # Note: New Ratio is (New / Previous_Total) to show recruitment pressure
    sub_df['Ratio_New'] = sub_df['Flow_New'] / sub_df['Prev_Headcount']

    return sub_df.dropna()


# Apply logic to every staff group
results = df_yearly.groupby('Staff_Type').apply(
    lambda x: calculate_markov_flows(x, ASSUMED_TURNOVER_RATE)
).reset_index(drop=True)

print("Data Processed. First 5 rows of calculated flows:")
print(results[['Staff_Type', 'Year', 'Headcount', 'Flow_New', 'Flow_Left']].head())

staff_type_to_plot = 'Total'  # Change this to 'Nurses & health visitors' etc. as needed
subset = results[results['Staff_Type'] == staff_type_to_plot]

plt.figure(figsize=(10, 5))
plt.plot(subset['Year'], subset['Prob_Retain'], label='Prob(Retain)', marker='o', color='green')
plt.plot(subset['Year'], subset['Prob_Left'], label='Prob(Left)', marker='x', color='red')
plt.plot(subset['Year'], subset['Ratio_New'], label='Recruitment Ratio (New)', marker='s',
         linestyle='--', color='blue')

plt.title(f'Markov Trends: {staff_type_to_plot} (Assumed {ASSUMED_TURNOVER_RATE * 100}% Base Turnover)')
plt.ylabel('Probability / Ratio')
plt.xlabel('Year')
plt.legend()
plt.grid(True, alpha=0.3)
plt.show()


# Model 2 - Markov + Monte Carlo + LSTM (Staff type only)

warnings.filterwarnings('ignore')
tf.get_logger().setLevel('ERROR')
df = pd.read_excel(file_name)

# Clean and Reshape
df.rename(columns={'Unnamed: 0': 'Staff_Type'}, inplace=True)
cols_to_drop = ['Latest Monthly Change', 'Latest Monthly Change (%)', 'Annual Change', 'Annual Change (%)']
df.drop(columns=[c for c in cols_to_drop if c in df.columns], inplace=True)

id_vars = ['Staff_Type']
val_vars = [c for c in df.columns if c not in id_vars]
df_long = pd.melt(df, id_vars=id_vars, value_vars=val_vars, var_name='Date', value_name='Headcount')
df_long['Date'] = pd.to_datetime(df_long['Date'], errors='coerce')
df_long['Year'] = df_long['Date'].dt.year
df_yearly = df_long.sort_values('Date').groupby(['Staff_Type', 'Year']).last().reset_index()
df_history = df_yearly[df_yearly['Year'].between(2011, 2024)].copy()

TURNOVER_RATE = 0.10


def calculate_markov_states(group):
    group = group.sort_values('Year')
    group['Prev_Headcount'] = group['Headcount'].shift(1)
    group['Flow_Left'] = group['Prev_Headcount'] * TURNOVER_RATE
    group['Flow_Retained'] = group['Prev_Headcount'] - group['Flow_Left']
    # New = Actual Current - Retained
    group['Flow_New'] = group['Headcount'] - group['Flow_Retained']
    # It represents: "For every 1 existing staff, how many NEW staff do we recruit?"
    group['Ratio_New'] = group['Flow_New'] / group['Prev_Headcount']
    return group.dropna()


# Apply to all data staff types..
markov_data = df_history.groupby('Staff_Type').apply(calculate_markov_states).reset_index(drop=True)


# MONTE CARLO SIMULATIONS
def monte_carlo_augmentation(series, n_simulations=1000, noise_scale=0.01):
    augmented_data = []
    base_values = series.values
    for _ in range(n_simulations):
        # Parametric Assumption: Data follows normal dist around the trend
        noise = np.random.normal(loc=0, scale=noise_scale, size=len(base_values))
        synthetic_path = base_values + noise
        augmented_data.append(synthetic_path)
    return np.array(augmented_data)


# LSTM
def train_predict_lstm(historical_ratios, years_to_project=6):
    # Data Augmentation
    sim_data = monte_carlo_augmentation(historical_ratios)
    look_back = 3  # Use previous 3 years to predict next year
    X, y = [], []

    # Create sequences from ALL simulations
    for seq in sim_data:
        for i in range(len(seq) - look_back):
            X.append(seq[i:i + look_back])
            y.append(seq[i + look_back])

    X = np.array(X)
    y = np.array(y)
    X = X.reshape((X.shape[0], X.shape[1], 1))

    model = Sequential()
    model.add(LSTM(50, activation='relu', input_shape=(look_back, 1)))
    model.add(Dense(1))
    model.compile(optimizer='adam', loss='mse')
    model.fit(X, y, epochs=15, batch_size=32, verbose=0)

    current_batch = historical_ratios.values[-look_back:].reshape((1, look_back, 1))
    forecast = []

    for _ in range(years_to_project):
        # Predict next ratio
        pred_ratio = model.predict(current_batch, verbose=0)[0][0]
        forecast.append(pred_ratio)
        current_batch_new = np.append(current_batch[:, 1:, :], [[[pred_ratio]]], axis=1)
        current_batch = current_batch_new

    return forecast


# Run Projection Loop
projections_list = []
unique_staff = markov_data['Staff_Type'].unique()
target_years = [2025, 2026, 2027, 2028, 2029, 2030]

print(f"Processing {len(unique_staff)} staff types. This may take a moment...")

for staff in unique_staff:
    subset = markov_data[markov_data['Staff_Type'] == staff]
    # Skip if too little data
    if len(subset) < 5:
        continue

    hist_ratios = subset['Ratio_New']
    try:
        future_ratios = train_predict_lstm(hist_ratios)
    except Exception as e:
        print(f"Skipping {staff} due to model error: {e}")
        continue

    last_headcount = subset['Headcount'].iloc[-1]
    current_hc = last_headcount

    for i, year in enumerate(target_years):
        pred_ratio_new = future_ratios[i]
        # Markov Logic for Next Year:
        # H(t+1) = Retained + New
        # H(t+1) = (H(t) * (1 - Turnover)) + (H(t) * Pred_Ratio_New)
        retained = current_hc * (1 - TURNOVER_RATE)
        left = current_hc * TURNOVER_RATE
        new_joiners = current_hc * pred_ratio_new
        next_hc = retained + new_joiners

        projections_list.append({
            'Staff_Type': staff,
            'Year': year,
            'Headcount': next_hc,
            'Ratio_New_Proj': pred_ratio_new,
            'Projected': True
        })
        current_hc = next_hc

df_projections = pd.DataFrame(projections_list)
df_final = pd.concat([df_history, df_projections], ignore_index=True)

print("--- Step 6: Population Analysis & Ranking ---")
pop_data = {
    2015: 54808676, 2016: 55289034, 2017: 55619548, 2018: 55924528,
    2019: 56230056, 2020: 56325961, 2021: 56554891, 2022: 57144395,
    2023: 57932470, 2024: 58568219, 2025: 58893277, 2026: 59137052,
    2027: 59372794, 2028: 59630431, 2029: 59913755, 2030: 60202256
}
df_pop = pd.DataFrame(list(pop_data.items()), columns=['Year', 'Population'])
df_final = df_final.merge(df_pop, on='Year', how='left')
df_final['Staff_per_1000'] = (df_final['Headcount'] / df_final['Population']) * 1000

# Identify Worst Performing
pivot = df_final[df_final['Year'].isin([2024, 2030])].pivot(
    index='Staff_Type', columns='Year', values='Staff_per_1000'
)
pivot['Change'] = pivot[2030] - pivot[2024]
pivot['Pct_Change'] = (pivot['Change'] / pivot[2024]) * 100

top_5_worst = pivot.sort_values('Pct_Change').head(5)
print(top_5_worst[['Pct_Change', 2024, 2030]])

plt.figure(figsize=(12, 7))
worst_types = top_5_worst.index.tolist()

for st in worst_types:
    data = df_final[df_final['Staff_Type'] == st]
    # Plot Actual
    act = data[data['Year'] <= 2024]
    proj = data[data['Year'] >= 2024]  # Overlap 2024 to connect lines

    p = plt.plot(act['Year'], act['Staff_per_1000'], marker='o', label=f"{st}")
    plt.plot(proj['Year'], proj['Staff_per_1000'], linestyle='--', color=p[0].get_color())

plt.axvline(x=2024, color='gray', linestyle=':', label='Projection Start')
plt.title(f"Hybrid Markov-LSTM Projection: Staff per 1000 Population\n"
          f"(Turnover Assumption: {TURNOVER_RATE * 100}%)")
plt.xlabel("Year")
plt.ylabel("Staff per 1000 People")
plt.legend()
plt.grid(True, alpha=0.3)
plt.show()

# Markov chains + Monte Carlo + LSTM (Regional)

warnings.filterwarnings('ignore')
tf.get_logger().setLevel('ERROR')

df = pd.read_excel(file_namer)

# Clean and Reshape
if 'Grand Total' in df.columns:
    df.drop(columns=['Grand Total'], inplace=True)

# Reshape from Wide to Long
id_vars = ['StaffGroup', 'RegionName_Corrected2']
val_vars = [c for c in df.columns if c not in id_vars]
df_long = pd.melt(df, id_vars=id_vars, value_vars=val_vars, var_name='Date', value_name='Headcount')

# Convert Date
df_long['Date'] = pd.to_datetime(df_long['Date'], errors='coerce')
df_long['Year'] = df_long['Date'].dt.year
df_yearly = df_long.sort_values('Date').groupby(
    ['RegionName_Corrected2', 'StaffGroup', 'Year']
).last().reset_index()

# Filter for history
df_history = df_yearly[df_yearly['Year'].between(2015, 2024)].copy()

REGIONAL_POP_2024 = {
    'London': 9_000_000,
    'Midlands': 10_900_000,  # East + West Midlands
    'East of England': 6_400_000,
    'North West': 7_500_000,
    'South East': 9_400_000,
    'south west': 5_800_000,
    'South West': 5_800_000,
    'North East and Yorkshire': 8_300_000,
    'England': 57_000_000  # Fallback
}

POP_GROWTH_RATE = 0.006  # 0.6% per year assumption
TURNOVER_RATE = 0.101


def calculate_markov_states(group):
    group = group.sort_values('Year')
    group['Prev_Headcount'] = group['Headcount'].shift(1)
    group['Flow_Left'] = group['Prev_Headcount'] * TURNOVER_RATE
    group['Flow_Retained'] = group['Prev_Headcount'] - group['Flow_Left']
    group['Flow_New'] = group['Headcount'] - group['Flow_Retained']
    group['Ratio_New'] = group['Flow_New'] / group['Prev_Headcount']
    return group.dropna()


def monte_carlo_augmentation(series, n_simulations=1000, noise_scale=0.01):
    augmented_data = []
    base_values = series.values
    for _ in range(n_simulations):
        noise = np.random.normal(loc=0, scale=noise_scale, size=len(base_values))
        augmented_data.append(base_values + noise)
    return np.array(augmented_data)


def train_predict_lstm(historical_ratios, years_to_project=6):
    sim_data = monte_carlo_augmentation(historical_ratios)
    look_back = 3
    X, y = [], []
    for seq in sim_data:
        for i in range(len(seq) - look_back):
            X.append(seq[i:i + look_back])
            y.append(seq[i + look_back])

    X = np.array(X).reshape((-1, look_back, 1))
    y = np.array(y)

    model = Sequential()
    model.add(LSTM(50, activation='relu', input_shape=(look_back, 1)))
    model.add(Dense(1))
    model.compile(optimizer='adam', loss='mse')
    model.fit(X, y, epochs=10, batch_size=32, verbose=0)

    current_batch = historical_ratios.values[-look_back:].reshape((1, look_back, 1))
    forecast = []
    for _ in range(years_to_project):
        pred = model.predict(current_batch, verbose=0)[0][0]
        forecast.append(pred)
        current_batch = np.append(current_batch[:, 1:, :], [[[pred]]], axis=1)
    return forecast


print("--- Step 3: Running Projections (This may take 1-2 mins) ---")
projections_list = []
target_years = [2025, 2026, 2027, 2028, 2029, 2030]
groups = df_history.groupby(['RegionName_Corrected2', 'StaffGroup'])

for (region, staff), group in groups:
    if len(group) < 5:
        continue

    try:
        markov_df = calculate_markov_states(group)
        if markov_df.empty:
            continue

        hist_ratios = markov_df['Ratio_New']
        future_ratios = train_predict_lstm(hist_ratios)

        current_hc = group['Headcount'].iloc[-1]

        for i, year in enumerate(target_years):
            pred_ratio = future_ratios[i]
            # H(t+1) = Retained + New
            retained = current_hc * (1 - TURNOVER_RATE)
            new_joiners = current_hc * pred_ratio
            next_hc = retained + new_joiners

            base_pop = REGIONAL_POP_2024.get(region, 5_000_000)  # Default if not found
            # Grow population from 2024 base
            years_from_2024 = year - 2024
            proj_pop = base_pop * ((1 + POP_GROWTH_RATE) ** years_from_2024)

            projections_list.append({
                'Region': region,
                'StaffGroup': staff,
                'Year': year,
                'Headcount': next_hc,
                'Population': proj_pop,
                'Staff_per_1000': (next_hc / proj_pop) * 1000,
                'Projected': True
            })
            current_hc = next_hc

    except Exception:
        continue

# Combine
df_projections = pd.DataFrame(projections_list)

# Get 2024 Actuals for comparison
df_2024 = df_history[df_history['Year'] == 2024].copy()
df_2024['Region'] = df_2024['RegionName_Corrected2']
df_2024['Population'] = df_2024['Region'].map(REGIONAL_POP_2024)
df_2024['Staff_per_1000'] = (df_2024['Headcount'] / df_2024['Population']) * 1000
df_2024['Projected'] = False
df_2030 = df_projections[df_projections['Year'] == 2030]

# Rank by % Change
comparison = pd.merge(
    df_2024[['Region', 'StaffGroup', 'Staff_per_1000']],
    df_2030[['Region', 'StaffGroup', 'Staff_per_1000']],
    on=['Region', 'StaffGroup'],
    suffixes=('_2024', '_2030')
)

comparison['Pct_Change'] = (
        (comparison['Staff_per_1000_2030'] - comparison['Staff_per_1000_2024']) /
        comparison['Staff_per_1000_2024']
) * 100

worst_5 = comparison.sort_values('Pct_Change').head(5)
print("\n--- RESULTS: TOP 5 WORST PERFORMING REGIONS ---")
print(worst_5)

# --- PLOTTING ---
plt.figure(figsize=(12, 6))
for idx, row in worst_5.iterrows():
    label = f"{row['Region']} - {row['StaffGroup']}"
    hist = df_history[
        (df_history['RegionName_Corrected2'] == row['Region']) &
        (df_history['StaffGroup'] == row['StaffGroup'])
    ]
    proj = df_projections[
        (df_projections['Region'] == row['Region']) &
        (df_projections['StaffGroup'] == row['StaffGroup'])
    ]

    base_pop = REGIONAL_POP_2024.get(row['Region'], 5_000_000)
    # Back-calculate pop for history (simple growth)
    hist_pops = [base_pop * ((1 + POP_GROWTH_RATE) ** (y - 2024)) for y in hist['Year']]
    hist_ratios = (hist['Headcount'] / hist_pops) * 1000

    full_years = list(hist['Year']) + list(proj['Year'])
    full_ratios = list(hist_ratios) + list(proj['Staff_per_1000'])

    plt.plot(full_years, full_ratios, marker='o', label=label)

plt.axvline(x=2024, color='gray', linestyle='--', label='Projection Start')
plt.title("Projected Decline: Staff per 1000 Population (Bottom 5 Regions)")
plt.ylabel("Staff per 1000 Population")
plt.xlabel("Year")
plt.legend()
plt.grid(True, alpha=0.3)
plt.savefig('regional_worst_5_projections.png')
plt.show()

# Staff/1000 pop analysis + results + discussion
file_path = os.path.join(BASE_DIR, "All staff data sets", "Regiona_staff_data1.xlsx")
TURNOVER_RATE = 0.101
MC_SIMULATIONS = 1000
MC_NOISE_SCALE = 0.01


def load_data(path):
    df = pd.read_excel(path)
    if 'Grand Total' in df.columns:
        df.drop(columns=['Grand Total'], inplace=True)
    id_vars = ['StaffGroup', 'RegionName_Corrected2']
    val_vars = [c for c in df.columns if c not in id_vars]
    df_long = pd.melt(df, id_vars=id_vars, value_vars=val_vars, var_name='Date', value_name='Headcount')
    df_long['Date'] = pd.to_datetime(df_long['Date'], errors='coerce')
    df_long['Year'] = df_long['Date'].dt.year
    df_yearly = df_long.sort_values('Date').groupby(
        ['RegionName_Corrected2', 'StaffGroup', 'Year']
    ).last().reset_index()
    return df_yearly[df_yearly['Year'].between(2015, 2024)].copy()


def get_ratios(group):
    group = group.sort_values('Year')
    group['Prev_Headcount'] = group['Headcount'].shift(1)
    group['Flow_Left'] = group['Prev_Headcount'] * TURNOVER_RATE
    group['Flow_Retained'] = group['Prev_Headcount'] - group['Flow_Left']
    group['Flow_New'] = group['Headcount'] - group['Flow_Retained']
    # PRACTICAL TESTING: Non-negativity constraint
    group.loc[group['Flow_New'] < 0, 'Flow_New'] = 0
    group['Ratio_New'] = group['Flow_New'] / group['Prev_Headcount']
    return group.dropna()


df_history = load_data(file_path)
test_case_df = df_history[
    (df_history['RegionName_Corrected2'] == 'south west') &
    (df_history['StaffGroup'] == 'Associate Specialist')
].copy()

# TEST 1: BACK-TESTING VALIDATION
markov_df = get_ratios(test_case_df)

train_df = markov_df[markov_df['Year'] <= 2021]
test_df = markov_df[markov_df['Year'] > 2021]
train_mean_ratio = train_df['Ratio_New'].mean()

current_hc = train_df.iloc[-1]['Headcount']
predictions = []
actuals = []

for year in [2022, 2023, 2024]:
    pred_hc = (current_hc * (1 - TURNOVER_RATE)) + (current_hc * train_mean_ratio)
    predictions.append(pred_hc)
    act_hc = test_df[test_df['Year'] == year]['Headcount'].values[0]
    actuals.append(act_hc)

    current_hc = pred_hc  # Update for recursion

# Calculate RMSE
rmse = np.sqrt(mean_squared_error(actuals, predictions))
print(f"Validation RMSE (2022-2024): {rmse:.2f}")

plt.figure(figsize=(10, 6))
years = [2022, 2023, 2024]
plt.plot(years, actuals, marker='o', label='Actual Headcount', color='navy', linewidth=2)
plt.plot(years, predictions, marker='x', linestyle='--', label='Back-test Prediction', color='red', linewidth=2)
plt.fill_between(years, actuals, predictions, color='gray', alpha=0.1, label='Error Margin')
plt.title("Fig 4.4.1: Back-Testing Validation (South West / Associate Specialist)")
plt.xticks(years)
plt.ylabel("Headcount")
plt.legend()
plt.grid(True, alpha=0.3)
plt.show()

last_hc_2024 = test_case_df.iloc[-1]['Headcount']
hist_ratios = markov_df['Ratio_New'].values
years_proj = range(2025, 2031)

sim_final_values = []

# Run 1000 Simulations
for _ in range(MC_SIMULATIONS):
    curr = last_hc_2024
    for _ in years_proj:
        noise = np.random.normal(0, MC_NOISE_SCALE)
        r = np.random.choice(hist_ratios) + noise
        curr = (curr * (1 - TURNOVER_RATE)) + (curr * max(0, r))
    sim_final_values.append(curr)

# PLOT 2: Hypothesis Distribution
plt.figure(figsize=(10, 6))
plt.hist(sim_final_values, bins=30, alpha=0.7, color='skyblue', edgecolor='black',
         label='Projected 2030 Outcomes (n=1000)')
plt.axvline(x=last_hc_2024, color='red', linestyle='--', linewidth=3, label='Null Hypothesis (2024 Baseline)')
plt.title("Fig 4.4.3: Hypothesis Testing - 2030 Projection Distribution")
plt.xlabel("Projected Headcount (2030)")
plt.ylabel("Frequency")
plt.legend()
plt.grid(True, alpha=0.3)
plt.show()

# Total staff flows & probabilities (Markov / national total)

try:
    df = pd.read_excel(file_name)
    # Here we took only total row for example.. we need to loop for all rows..
    total_df = df[df[df.columns[0]] == 'Total'].copy()
    total_df = total_df.set_index(total_df.columns[0])
    total_df = total_df.transpose()
    total_df = total_df.rename(columns={'Total': 'TotalStaff'})
    droprows = ['Latest Monthly Change', 'Latest Monthly Change (%)',
                'Annual Change', 'Annual Change (%)']
    total_df = total_df.drop(droprows, errors='ignore')
    total_df.index = pd.to_datetime(total_df.index)
    total_staff_data = total_df['TotalStaff']
    total_staff_series = total_staff_data

    # convert to numeric..
    total_staff_series = pd.to_numeric(total_staff_series, errors='coerce')
    yearly_avg_total = total_staff_series.resample('Y').mean()
    states_df = pd.DataFrame({'Total': yearly_avg_total})
    states_df.index.name = 'Year'
    states_df['Total_Prev_Year'] = states_df['Total'].shift(1)
    states_df['NetChange'] = states_df['Total'] - states_df['Total_Prev_Year']

    states_df['New'] = states_df['NetChange'].apply(lambda x: max(0, x))
    states_df['Left'] = states_df['NetChange'].apply(lambda x: max(0, -x))
    states_df['Retained'] = np.where(
        states_df['NetChange'] > 0,
        states_df['Total_Prev_Year'],
        states_df['Total']
    )
    first_year = states_df.index.min()
    states_df.loc[first_year, 'New'] = states_df.loc[first_year, 'Total']
    states_df.loc[first_year, 'Retained'] = 0
    states_df.loc[first_year, 'Left'] = 0

    # Calculate Transition Probabilities here...
    states_df['p_Retain'] = states_df['Retained'] / states_df['Total_Prev_Year']
    states_df['p_Left'] = states_df['Left'] / states_df['Total_Prev_Year']
    states_df['p_New_Input'] = states_df['New'] / states_df['Total_Prev_Year']

    print("\nYearly Staff Flows & Probabilities (Calculated)")
    print(states_df)

    model_data = states_df[states_df.index.year < 2025].copy()
    avg_p_Retain = model_data['p_Retain'].mean()
    avg_p_Left = model_data['p_Left'].mean()
    avg_p_New_Input = model_data['p_New_Input'].mean()

    print("\n Average Transition Probabilities (Model based on 2011-2024)")
    print(f"Average Probability (Staff -> Retained): {avg_p_Retain:.6f}")
    print(f"Average Probability (Staff -> Left):     {avg_p_Left:.6f}")
    print(f"(Check: Sum = {avg_p_Retain + avg_p_Left:.6f})")
    print(f"\nAverage New Staff Input Rate (as % of last year's total): {avg_p_New_Input:.6f}")

    try:
        total_2024 = states_df.loc[states_df.index.year == 2024, 'Total'].iloc[0]
        # Project 2025 counts using the average probabilities
        projected_Retained_2025 = total_2024 * avg_p_Retain
        projected_New_2025 = total_2024 * avg_p_New_Input
        projected_Total_2025 = projected_Retained_2025 + projected_New_2025
        prop_New_2025 = projected_New_2025 / projected_Total_2025
        prop_Retained_2025 = projected_Retained_2025 / projected_Total_2025

        print("\n PREDICTED State for 2025 (Based on Model)")
        print(f"Projected Total Staff:    {projected_Total_2025:,.0f}")
        print(f"Projected New Staff:      {projected_New_2025:,.0f} ({prop_New_2025:.2%})")
        print(f"Projected Retained Staff: {projected_Retained_2025:,.0f} ({prop_Retained_2025:.2%})")

    except IndexError:
        print("\nCould not find 2024 data to make a prediction for 2025.")

    try:
        actual_2025_data = states_df.loc[states_df.index.year == 2025].iloc[0]
        actual_total = actual_2025_data['Total']
        actual_new = actual_2025_data['New']
        actual_retained = actual_2025_data['Retained']

        if actual_total > 0:
            prop_actual_new = actual_new / actual_total
            prop_actual_retained = actual_retained / actual_total

            print("\n CALCULATED State for 2025 (Based on partial 2025 data in file)")
            print(f"Calculated Total Staff (Avg):    {actual_total:,.0f}")
            print(f"Calculated New Staff:      {actual_new:,.0f} ({prop_actual_new:.2%})")
            print(f"Calculated Retained Staff: {actual_retained:,.0f} ({prop_actual_retained:.2%})")
        else:
            print("\nCalculated 2025 data = 0")

    except IndexError:
        print("\nNo data found.")

except Exception as e:
    print(f"An error occurred: {e}")


# Regional TS loading and plotting


sns.set_theme(style="whitegrid")
plt.rcParams['figure.figsize'] = (12, 6)
plt.rcParams['lines.linewidth'] = 2.5


def load_and_clean_data(file_namer, file_type='regional'):
    """
    Loads data and transforms it into a Long-Format Time Series.
    file_type: 'regional' for the regional file, 'national' for the staff type file.
    """
    df = pd.read_excel(file_namer)

    if file_type == 'regional':
        # Drop 'Grand Total' if it exists
        if 'Grand Total' in df.columns:
            df = df.drop(columns=['Grand Total'])

        # Melt the dataframe: Turn date columns into rows
        id_vars = ['StaffGroup', 'RegionName_Corrected2']
        date_cols = [c for c in df.columns if c not in id_vars]

        df_long = df.melt(id_vars=id_vars, value_vars=date_cols,
                          var_name='Date', value_name='Headcount')

    else:  # National file
        # Rename first column to StaffGroup
        df.rename(columns={df.columns[0]: 'StaffGroup'}, inplace=True)

        # Drop summary rows at the bottom
        rows_to_drop = ['Latest Monthly Change', 'Latest Monthly Change (%)',
                        'Annual Change', 'Annual Change (%)']
        df = df[~df['StaffGroup'].isin(rows_to_drop)]

        # Melt
        id_vars = ['StaffGroup']
        date_cols = [c for c in df.columns if c not in id_vars]

        df_long = df.melt(id_vars=id_vars, value_vars=date_cols,
                          var_name='Date', value_name='Headcount')

        # Add a dummy region column for consistency
        df_long['RegionName_Corrected2'] = 'National'

    # Convert Date to datetime objects
    df_long['Date'] = pd.to_datetime(df_long['Date'], errors='coerce')

    # Ensure Headcount is numeric
    df_long['Headcount'] = pd.to_numeric(df_long['Headcount'], errors='coerce')

    return df_long.dropna(subset=['Date', 'Headcount'])


# Load dataframes
df_regional = load_and_clean_data(file_namer, file_type='regional')

print("Data Loaded Successfully!")
print(df_regional.head())


def plot_regional_trends(df):
    """Aggregates all staff types per region and plots the total trend."""
    df_clean = df[df['StaffGroup'] != 'HCHS Doctors']
    daily_region_totals = df_clean.groupby(['Date', 'RegionName_Corrected2'])['Headcount'].sum().reset_index()

    plt.figure(figsize=(14, 8))
    sns.lineplot(data=daily_region_totals, x='Date', y='Headcount',
                 hue='RegionName_Corrected2', palette='tab10')

    plt.title('Total Staff Headcount Trends by Region (2014-2025)', fontsize=16)
    plt.ylabel('Total Headcount', fontsize=12)
    plt.xlabel('Date', fontsize=12)
    plt.legend(title='Region', bbox_to_anchor=(1.05, 1), loc='upper left')
    plt.tight_layout()
    plt.grid(True, alpha=0.3)
    plt.show()


plot_regional_trends(df_regional)


def plot_specific_staff_comparison(df, staff_group_name):
    """Plots a single staff type comparison across all regions."""
    subset = df[df['StaffGroup'] == staff_group_name]

    plt.figure(figsize=(14, 8))
    sns.lineplot(data=subset, x='Date', y='Headcount',
                 hue='RegionName_Corrected2', marker='o', markevery=12)  # Marker every 12 months

    plt.title(f'Trend Comparison: {staff_group_name} by Region', fontsize=16)
    plt.ylabel('Headcount', fontsize=12)
    plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
    plt.tight_layout()
    plt.show()


plot_specific_staff_comparison(df_regional, "Associate Specialist")
# plot_specific_staff_comparison(df_regional, "Consultant")


def plot_national_staff_groups(df):
    """Plots the trends of major staff groups at the national level."""
    subset = df[df['StaffGroup'] != 'Total']

    plt.figure(figsize=(14, 8))
    sns.lineplot(data=subset, x='Date', y='Headcount', hue='StaffGroup')

    plt.title('National Trends by Staff Group', fontsize=16)
    plt.ylabel('Headcount', fontsize=12)
    plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left', title="Staff Group")
    plt.yscale('log')  # Optional: Use Log scale if numbers vary widely
    plt.tight_layout()
    plt.show()


def generate_summary_statistics(df, group_cols=['RegionName_Corrected2', 'StaffGroup']):
    """
    Calculates Start, End, Change, and % Growth for each group.
    """
    stats_list = []

    grouped = df.groupby(group_cols)

    for name, group in grouped:
        group = group.sort_values('Date')

        if len(group) < 2:
            continue

        start_date = group['Date'].iloc[0]
        end_date = group['Date'].iloc[-1]
        start_val = group['Headcount'].iloc[0]
        end_val = group['Headcount'].iloc[-1]

        net_change = end_val - start_val
        pct_change = (net_change / start_val) * 100 if start_val != 0 else 0

        if isinstance(name, tuple):
            region, staff = name
        else:
            region = "National"
            staff = name

        stats_list.append({
            'Region': region,
            'Staff Type': staff,
            'Start Date': start_date.strftime('%Y-%m'),
            'End Date': end_date.strftime('%Y-%m'),
            'Start Count': start_val,
            'End Count': end_val,
            'Net Change': net_change,
            'Growth (%)': round(pct_change, 2)
        })

    stats_df = pd.DataFrame(stats_list)
    return stats_df.sort_values('Growth (%)', ascending=False)


stats_table = generate_summary_statistics(df_regional)

print("\nTop 10 Growing Staff Groups/Regions:")


print("\nTop 10 Shrinking Staff Groups/Regions:")



# National staff analysis & summary tables

sns.set_theme(style="whitegrid")
plt.rcParams['figure.figsize'] = (14, 8)
plt.rcParams['lines.linewidth'] = 2.5


def analyze_national_staff_data(file_name):
    print(f"Loading data from: {file_name}")
    try:
        df = pd.read_excel(file_name)

        df.rename(columns={df.columns[0]: 'StaffGroup'}, inplace=True)
        rows_to_drop = ['Latest Monthly Change', 'Latest Monthly Change (%)',
                        'Annual Change', 'Annual Change (%)', 'Total']
        df_clean = df[~df['StaffGroup'].isin(rows_to_drop)].copy()

        date_cols = []
        for col in df.columns:
            try:
                pd.to_datetime(col)
                date_cols.append(col)
            except Exception:
                pass

        df_long = df_clean.melt(id_vars=['StaffGroup'], value_vars=date_cols,
                                var_name='Date', value_name='Headcount')
        df_long['Date'] = pd.to_datetime(df_long['Date'])
        df_long['Headcount'] = pd.to_numeric(df_long['Headcount'], errors='coerce')

        plt.figure(figsize=(14, 8))
        sns.lineplot(data=df_long, x='Date', y='Headcount', hue='StaffGroup', palette='tab20')

        plt.title('National Staff Headcount Trends (2010-2025)', fontsize=16)
        plt.xlabel('Year', fontsize=12)
        plt.ylabel('Headcount', fontsize=12)
        plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left', title="Staff Group")
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.show()

        stats_list = []
        grouped = df_long.groupby('StaffGroup')

        for name, group in grouped:
            group = group.sort_values('Date')
            if len(group) < 2:
                continue

            start_val = group['Headcount'].iloc[0]
            end_val = group['Headcount'].iloc[-1]
            net_change = end_val - start_val

            if start_val == 0:
                growth = float('inf') if end_val > 0 else 0
            else:
                growth = (net_change / start_val) * 100

            stats_list.append({
                'Staff Group': name,
                'Start Count': int(start_val),
                'End Count': int(end_val),
                'Net Change': int(net_change),
                'Growth (%)': round(growth, 2)
            })

        stats_df = pd.DataFrame(stats_list).sort_values('Growth (%)', ascending=False)

        print("\n--- Summary Statistics (Sorted by Growth %) ---")
        

        return stats_df

    except Exception as e:
        print(f"An error occurred: {e}")


stats = analyze_national_staff_data(file_name)

pd.set_option('display.max_columns', None)
pd.set_option('display.width', 1000)


def generate_top_bottom_growth_tables(file_name):
    print(f"--- Loading and Analyzing Data from: {file_name} ---")

    try:
        df = pd.read_excel(file_name)

        df.rename(columns={df.columns[0]: 'StaffGroup'}, inplace=True)

        rows_to_drop = ['Latest Monthly Change', 'Latest Monthly Change (%)',
                        'Annual Change', 'Annual Change (%)', 'Total']
        df_clean = df[~df['StaffGroup'].isin(rows_to_drop)].copy()

        date_cols = []
        for col in df.columns:
            try:
                pd.to_datetime(col)
                date_cols.append(col)
            except Exception:
                pass

        stats_list = []

        for index, row in df_clean.iterrows():
            staff_group = row['StaffGroup']

            ts = row[date_cols]
            ts_valid = ts.dropna()

            if len(ts_valid) < 2:
                continue

            start_date = pd.to_datetime(ts_valid.index[0])
            end_date = pd.to_datetime(ts_valid.index[-1])
            start_val = ts_valid.iloc[0]
            end_val = ts_valid.iloc[-1]

            net_change = end_val - start_val

            if start_val == 0:
                growth_pct = float('inf') if end_val > 0 else 0
            else:
                growth_pct = (net_change / start_val) * 100

            stats_list.append({
                'Staff Group': staff_group,
                'Period': f"{start_date.strftime('%Y-%m')} to {end_date.strftime('%Y-%m')}",
                'Start Count': int(start_val),
                'End Count': int(end_val),
                'Net Change': int(net_change),
                'Growth (%)': round(growth_pct, 2)
            })

        stats_df = pd.DataFrame(stats_list)

        top_10 = stats_df.sort_values('Growth (%)', ascending=False).head(10)
        bottom_10 = stats_df.sort_values('Growth (%)', ascending=True).head(10)

        print("\n" + "=" * 80)
        print("TOP 10 STAFF GROUPS WITH HIGHEST GROWTH")
        print("=" * 80)
        

        print("\n" + "=" * 80)
        print("TOP 10 STAFF GROUPS WITH LEAST GROWTH (OR LARGEST DECLINE)")
        print("=" * 80)
        

    except Exception as e:
        print(f"An error occurred: {e}")


generate_top_bottom_growth_tables(file_name)

# UK population projection

sns.set_theme(style="whitegrid")
plt.rcParams['font.family'] = 'sans-serif'


def plot_uk_population_projection():
    data = {
        'Year': [
            2010, 2011, 2012, 2013, 2014, 2015, 2016, 2017, 2018, 2019,
            2020, 2021, 2022, 2023, 2024,
            2025, 2026, 2027, 2028, 2029, 2030
        ],
        'Population_Million': [
            62.76, 63.26, 63.70, 64.13, 64.60, 65.11, 65.65, 66.06, 66.46, 66.84,
            67.08, 67.03, 67.57, 68.30, 69.28,
            69.90, 70.40, 70.90, 71.30, 71.70, 72.10
        ],
        'Type': [
            'Actual', 'Actual', 'Actual', 'Actual', 'Actual', 'Actual', 'Actual', 'Actual', 'Actual', 'Actual',
            'Actual', 'Actual', 'Actual', 'Actual', 'Actual',
            'Projected', 'Projected', 'Projected', 'Projected', 'Projected', 'Projected'
        ]
    }

    df = pd.DataFrame(data)
    df['Growth_Rate'] = df['Population_Million'].pct_change() * 100
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 10), sharex=True,
                                   gridspec_kw={'height_ratios': [2, 1]})

    actuals = df[df['Type'] == 'Actual']
    ax1.plot(actuals['Year'], actuals['Population_Million'],
             color='#1f77b4', linewidth=3, marker='o', label='Actual (ONS Estimates)')

    projection_data = df[df['Year'] >= 2024]
    ax1.plot(projection_data['Year'], projection_data['Population_Million'],
             color='#d62728', linewidth=3, linestyle='--', marker='x', label='Projected (ONS 2022-based)')

    ax1.set_title('UK Population: Actual (2010-2024) vs Projected (2025-2030)',
                  fontsize=16, fontweight='bold')
    ax1.set_ylabel('Population (Millions)', fontsize=12)
    ax1.legend(loc='upper left', fontsize=12)
    ax1.grid(True, alpha=0.3)

    val_2030 = df.loc[df['Year'] == 2030, 'Population_Million'].values[0]
    ax1.annotate(f"{val_2030}m", (2030, val_2030), xytext=(-35, 10),
                 textcoords='offset points', fontsize=12, fontweight='bold', color='#d62728')

    colors = ['#1f77b4' if t == 'Actual' else '#d62728' for t in df['Type']]
    bars = ax2.bar(df['Year'], df['Growth_Rate'], color=colors, alpha=0.7)
    ax2.set_title('Annual Population Growth Rate (%)', fontsize=14)
    ax2.set_ylabel('Growth %', fontsize=12)
    ax2.set_xlabel('Year', fontsize=12)
    ax2.axhline(0, color='black', linewidth=1)
    ax2.grid(True, alpha=0.3)
    for bar in bars:
        height = bar.get_height()
        if not pd.isna(height):
            ax2.text(bar.get_x() + bar.get_width() / 2., height + 0.05,
                     f'{height:.1f}%', ha='center', va='bottom', fontsize=9)

    plt.tight_layout()
    plt.show()


plot_uk_population_projection()


# Revenue / Expenditure data plots

sns.set_theme(style="whitegrid")
plt.rcParams['font.family'] = 'sans-serif'


def plot_nhs_expenditure(file_nhs_expenditure):
    print(f"--- Generating Expenditure Plots for: {file_nhs_expenditure} ---")

    df = pd.read_excel(file_nhs_expenditure)
    df['GDP_Percent'] = df['perc GDP'] * 100
    fig, ax1 = plt.subplots(figsize=(14, 8))

    color_exp = '#1f77b4'  # Blue
    bars = ax1.bar(df['Financial Year'], df['Net Expenditure (in Billion Pounds)'],
                   color=color_exp, alpha=0.65, label='Net Expenditure (£ Billions)')

    ax1.set_xlabel('Financial Year', fontsize=12)
    ax1.set_ylabel('Net Expenditure (£ Billions)', fontsize=12,
                   color=color_exp, fontweight='bold')
    ax1.tick_params(axis='y', labelcolor=color_exp)
    ax1.grid(False)

    for bar in bars:
        height = bar.get_height()
        ax1.text(bar.get_x() + bar.get_width() / 2., height - 15,
                 f'£{int(height)}bn', ha='center', va='top',
                 color='white', fontweight='bold', fontsize=10)

    ax2 = ax1.twinx()
    color_gdp = '#d62728'  # Red
    ax2.plot(df['Financial Year'], df['GDP_Percent'], color=color_gdp,
             marker='o', linewidth=3, label='% of GDP')

    ax2.set_ylabel('% of GDP', fontsize=12, color=color_gdp, fontweight='bold')
    ax2.tick_params(axis='y', labelcolor=color_gdp)
    ax2.grid(True, alpha=0.3)

    for i, txt in enumerate(df['GDP_Percent']):
        ax2.annotate(f"{txt:.1f}%", (df['Financial Year'][i], df['GDP_Percent'][i]),
                     textcoords="offset points", xytext=(0, 10), ha='center',
                     color=color_gdp, fontweight='bold')

    plt.title('NHS Net Expenditure vs % of GDP (2009/10 - Latest)',
              fontsize=16, fontweight='bold')
    plt.setp(ax1.get_xticklabels(), rotation=45, ha="right")

    fig.tight_layout()
    plt.show()


plot_nhs_expenditure(file_nhs_expenditure)
