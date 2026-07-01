"""
Delhivery - EDA visuals + Hypothesis Testing / Comparison Analysis
"""
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats

sns.set_style('whitegrid')
plt.rcParams['figure.dpi'] = 110

trip = pd.read_csv('trip_level_data.csv')
print(f"Trip-level rows: {trip.shape}")

num_cols = ['od_time_diff_min','start_scan_to_end_scan','actual_time','osrm_time',
            'actual_distance_to_destination','osrm_distance','segment_actual_time',
            'segment_osrm_time','segment_osrm_distance']

# ---------------------------------------------------------------
# A. Distribution plots (continuous vars) + boxplots (categorical)
# ---------------------------------------------------------------
fig, axes = plt.subplots(3, 3, figsize=(16, 12))
for ax, col in zip(axes.flatten(), num_cols):
    sns.histplot(trip[col], bins=50, kde=True, ax=ax, color='#4C72B0')
    ax.set_title(col)
fig.suptitle('Distribution of Continuous Variables (Trip Level)', fontsize=14)
plt.tight_layout()
plt.savefig('outputs/01_distributions.png', bbox_inches='tight')
plt.close()

fig, axes = plt.subplots(1, 2, figsize=(12, 5))
sns.boxplot(x='route_type', y='actual_time', data=trip, ax=axes[0])
axes[0].set_title('Actual Time by Route Type')
sns.countplot(x='route_type', data=trip, ax=axes[1])
axes[1].set_title('Trip Count by Route Type')
plt.tight_layout()
plt.savefig('outputs/02_route_type_boxplot.png', bbox_inches='tight')
plt.close()
print("Saved distribution & boxplot charts.")

# ---------------------------------------------------------------
# B. Comparison 1: od_time_diff_min vs start_scan_to_end_scan (sanity check)
# ---------------------------------------------------------------
diff1 = trip['od_time_diff_min'] - trip['start_scan_to_end_scan']
print(f"\n[Check 1] od_time_diff_min vs start_scan_to_end_scan")
print(f"Mean diff: {diff1.mean():.4f} min, Max abs diff: {diff1.abs().max():.4f}")
t_stat, p_val = stats.ttest_rel(trip['od_time_diff_min'], trip['start_scan_to_end_scan'])
print(f"Paired t-test: t={t_stat:.3f}, p={p_val:.4g}")

fig, ax = plt.subplots(figsize=(6,6))
ax.scatter(trip['start_scan_to_end_scan'], trip['od_time_diff_min'], alpha=0.2, s=8)
ax.plot([0, trip['start_scan_to_end_scan'].max()], [0, trip['start_scan_to_end_scan'].max()], 'r--')
ax.set_xlabel('start_scan_to_end_scan'); ax.set_ylabel('od_time_diff_min')
ax.set_title('Sanity Check: od duration vs scan-to-scan duration')
plt.tight_layout()
plt.savefig('outputs/03_check1_od_vs_scan.png', bbox_inches='tight')
plt.close()

# ---------------------------------------------------------------
# C. Comparison 2: actual_time (agg) vs osrm_time (agg)
# ---------------------------------------------------------------
print(f"\n[Check 2] actual_time vs osrm_time (aggregated, trip-level)")
print(f"Mean actual_time: {trip['actual_time'].mean():.2f} | Mean osrm_time: {trip['osrm_time'].mean():.2f}")
t_stat, p_val = stats.ttest_rel(trip['actual_time'], trip['osrm_time'])
print(f"Paired t-test: t={t_stat:.3f}, p={p_val:.4g}")
pct_higher = (trip['actual_time'] > trip['osrm_time']).mean() * 100
print(f"% of trips where actual_time > osrm_time: {pct_higher:.1f}%")

fig, axes = plt.subplots(1, 2, figsize=(13, 5))
sns.histplot(trip['actual_time'], bins=60, color='tomato', label='actual_time', kde=True, ax=axes[0], stat='density')
sns.histplot(trip['osrm_time'], bins=60, color='steelblue', label='osrm_time', kde=True, ax=axes[0], stat='density')
axes[0].legend(); axes[0].set_title('actual_time vs osrm_time distribution')
axes[0].set_xlim(0, trip['actual_time'].quantile(0.95))
axes[1].scatter(trip['osrm_time'], trip['actual_time'], alpha=0.15, s=8)
lim = trip[['osrm_time','actual_time']].quantile(0.98).max()
axes[1].plot([0, lim], [0, lim], 'r--', label='y=x (perfect match)')
axes[1].set_xlim(0, lim); axes[1].set_ylim(0, lim)
axes[1].set_xlabel('osrm_time'); axes[1].set_ylabel('actual_time'); axes[1].legend()
axes[1].set_title('actual_time vs osrm_time scatter')
plt.tight_layout()
plt.savefig('outputs/04_check2_actual_vs_osrm_time.png', bbox_inches='tight')
plt.close()

# ---------------------------------------------------------------
# D. Comparison 3: actual_time vs segment_actual_time (agg)
# ---------------------------------------------------------------
print(f"\n[Check 3] actual_time vs segment_actual_time (aggregated)")
diff3 = trip['actual_time'] - trip['segment_actual_time']
print(f"Mean diff: {diff3.mean():.4f}, Max abs diff: {diff3.abs().max():.4f}")
t_stat, p_val = stats.ttest_rel(trip['actual_time'], trip['segment_actual_time'])
print(f"Paired t-test: t={t_stat:.3f}, p={p_val:.4g}")

# ---------------------------------------------------------------
# E. Comparison 4: osrm_distance vs segment_osrm_distance (agg)
# ---------------------------------------------------------------
print(f"\n[Check 4] osrm_distance vs segment_osrm_distance (aggregated)")
diff4 = trip['osrm_distance'] - trip['segment_osrm_distance']
print(f"Mean diff: {diff4.mean():.6f}, Max abs diff: {diff4.abs().max():.6f}")
t_stat, p_val = stats.ttest_rel(trip['osrm_distance'], trip['segment_osrm_distance'])
print(f"Paired t-test: t={t_stat:.3f}, p={p_val:.4g}")

# ---------------------------------------------------------------
# F. Comparison 5: osrm_time vs segment_osrm_time (agg)
# ---------------------------------------------------------------
print(f"\n[Check 5] osrm_time vs segment_osrm_time (aggregated)")
diff5 = trip['osrm_time'] - trip['segment_osrm_time']
print(f"Mean diff: {diff5.mean():.6f}, Max abs diff: {diff5.abs().max():.6f}")
t_stat, p_val = stats.ttest_rel(trip['osrm_time'], trip['segment_osrm_time'])
print(f"Paired t-test: t={t_stat:.3f}, p={p_val:.4g}")

fig, axes = plt.subplots(1, 3, figsize=(16, 5))
for ax, (a, b, title) in zip(axes, [
    ('actual_time','segment_actual_time','actual_time vs segment_actual_time'),
    ('osrm_distance','segment_osrm_distance','osrm_distance vs segment_osrm_distance'),
    ('osrm_time','segment_osrm_time','osrm_time vs segment_osrm_time')]):
    lim = trip[[a,b]].quantile(0.98).max()
    ax.scatter(trip[b], trip[a], alpha=0.15, s=8)
    ax.plot([0, lim], [0, lim], 'r--')
    ax.set_xlim(0, lim); ax.set_ylim(0, lim)
    ax.set_xlabel(b); ax.set_ylabel(a); ax.set_title(title)
plt.tight_layout()
plt.savefig('outputs/05_checks_3_4_5_scatter.png', bbox_inches='tight')
plt.close()

print("\nAll EDA charts saved to outputs/")
