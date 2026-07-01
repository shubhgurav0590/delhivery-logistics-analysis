"""
Delhivery - Outlier Treatment (IQR capping) + One-Hot Encoding + Scaling
"""
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import StandardScaler, MinMaxScaler

sns.set_style('whitegrid')
trip = pd.read_csv('trip_level_data.csv')

num_cols = ['od_time_diff_min','start_scan_to_end_scan','actual_time','osrm_time',
            'actual_distance_to_destination','osrm_distance','segment_actual_time',
            'segment_osrm_time','segment_osrm_distance']

# ---------------------------------------------------------------
# Before/after boxplots
# ---------------------------------------------------------------
fig, axes = plt.subplots(1, 2, figsize=(12, 5))
sns.boxplot(data=trip[num_cols], ax=axes[0], orient='h')
axes[0].set_title('Before Outlier Capping')

# IQR capping (Winsorize) - preserves row count, business-relevant long-haul trips kept
trip_capped = trip.copy()
cap_bounds = {}
for col in num_cols:
    Q1, Q3 = trip[col].quantile([0.25, 0.75])
    IQR = Q3 - Q1
    lower, upper = max(0, Q1 - 1.5*IQR), Q3 + 1.5*IQR
    cap_bounds[col] = (lower, upper)
    trip_capped[col] = trip_capped[col].clip(lower, upper)

sns.boxplot(data=trip_capped[num_cols], ax=axes[1], orient='h')
axes[1].set_title('After IQR Capping')
plt.tight_layout()
plt.savefig('outputs/06_outlier_before_after.png', bbox_inches='tight')
plt.close()

print("Outlier bounds used for capping:")
for col, (l, u) in cap_bounds.items():
    print(f"  {col:35s} -> [{l:.2f}, {u:.2f}]")

# flag long-haul trips separately (business-relevant, not deleted)
trip_capped['is_long_haul_outlier'] = (
    (trip['actual_distance_to_destination'] > cap_bounds['actual_distance_to_destination'][1])
).astype(int)
print(f"\nLong-haul outlier trips flagged: {trip_capped['is_long_haul_outlier'].sum()} "
      f"({trip_capped['is_long_haul_outlier'].mean()*100:.1f}%)")

# ---------------------------------------------------------------
# One-hot encoding of route_type
# ---------------------------------------------------------------
trip_encoded = pd.get_dummies(trip_capped, columns=['route_type'], prefix='route_type')
print(f"\nColumns after one-hot encoding route_type: {[c for c in trip_encoded.columns if 'route_type' in c]}")

# ---------------------------------------------------------------
# Scaling - both StandardScaler and MinMaxScaler versions saved
# ---------------------------------------------------------------
std_scaler = StandardScaler()
mm_scaler = MinMaxScaler()

trip_std = trip_encoded.copy()
trip_std[num_cols] = std_scaler.fit_transform(trip_encoded[num_cols])

trip_mm = trip_encoded.copy()
trip_mm[num_cols] = mm_scaler.fit_transform(trip_encoded[num_cols])

trip_encoded.to_csv('trip_final_capped_encoded.csv', index=False)   # unscaled, capped, encoded
trip_std.to_csv('trip_final_standard_scaled.csv', index=False)
trip_mm.to_csv('trip_final_minmax_scaled.csv', index=False)

print("\nSaved: trip_final_capped_encoded.csv, trip_final_standard_scaled.csv, trip_final_minmax_scaled.csv")
print("\nFinal shape:", trip_encoded.shape)
print(trip_std[num_cols].describe().loc[['mean','std']])
