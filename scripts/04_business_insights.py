"""
Delhivery - Business Insights
"""
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns

sns.set_style('whitegrid')
trip = pd.read_csv('trip_final_capped_encoded.csv')

# ---------------------------------------------------------------
# 1. Where do most orders originate? (state level)
# ---------------------------------------------------------------
state_orders = trip['source_state'].value_counts().head(10)
print("Top 10 source states by trip count:\n", state_orders)

fig, ax = plt.subplots(figsize=(10, 6))
state_orders.sort_values().plot(kind='barh', ax=ax, color='#4C72B0')
ax.set_title('Top 10 States by Number of Trips Originated')
ax.set_xlabel('Number of Trips')
plt.tight_layout()
plt.savefig('outputs/07_top_states.png', bbox_inches='tight')
plt.close()

# ---------------------------------------------------------------
# 2. Busiest corridors (source_city -> destination_city)
# ---------------------------------------------------------------
trip['corridor'] = trip['source_city'] + ' -> ' + trip['destination_city']
corridor_stats = trip.groupby('corridor').agg(
    trip_count=('corridor', 'count'),
    avg_distance=('actual_distance_to_destination', 'mean'),
    avg_actual_time=('actual_time', 'mean'),
    avg_osrm_time=('osrm_time', 'mean')
).sort_values('trip_count', ascending=False)

top_corridors = corridor_stats[corridor_stats['trip_count'] >= 5].head(10)
print("\nTop 10 busiest corridors (min 5 trips):\n", top_corridors)

fig, ax = plt.subplots(figsize=(11, 6))
top_corridors['trip_count'].sort_values().plot(kind='barh', ax=ax, color='#DD8452')
ax.set_title('Top 10 Busiest Corridors by Trip Count')
ax.set_xlabel('Number of Trips')
plt.tight_layout()
plt.savefig('outputs/08_top_corridors.png', bbox_inches='tight')
plt.close()

# ---------------------------------------------------------------
# 3. Actual vs OSRM time gap by route type
# ---------------------------------------------------------------
gap_by_route = trip.groupby(trip['route_type_FTL'].map({True:'FTL', False:'Carting'})).agg(
    avg_actual_time=('actual_time', 'mean'),
    avg_osrm_time=('osrm_time', 'mean'),
    trip_count=('actual_time', 'count')
)
gap_by_route['gap_pct'] = (gap_by_route['avg_actual_time'] - gap_by_route['avg_osrm_time']) / gap_by_route['avg_osrm_time'] * 100
print("\nActual vs OSRM time gap by route type:\n", gap_by_route)

# ---------------------------------------------------------------
# 4. Time-of-day / day-of-week patterns
# ---------------------------------------------------------------
weekday_order = ['Monday','Tuesday','Wednesday','Thursday','Friday','Saturday','Sunday']
weekday_counts = trip['trip_creation_weekday'].value_counts().reindex(weekday_order)
print("\nTrips by weekday:\n", weekday_counts)

hour_counts = trip['trip_creation_hour'].value_counts().sort_index()

fig, axes = plt.subplots(1, 2, figsize=(14, 5))
weekday_counts.plot(kind='bar', ax=axes[0], color='#55A868')
axes[0].set_title('Trips Created by Day of Week')
axes[0].set_ylabel('Trip Count')
hour_counts.plot(kind='bar', ax=axes[1], color='#8172B2')
axes[1].set_title('Trips Created by Hour of Day')
axes[1].set_xlabel('Hour')
plt.tight_layout()
plt.savefig('outputs/09_time_patterns.png', bbox_inches='tight')
plt.close()

# ---------------------------------------------------------------
# 5. Multi-leg trips - do they take disproportionately longer / cause more delay?
# ---------------------------------------------------------------
leg_gap = trip.groupby('num_legs').agg(
    trip_count=('num_legs','count'),
    avg_gap_pct=('actual_time', lambda x: None)  # placeholder
)
trip['time_gap_pct'] = (trip['actual_time'] - trip['osrm_time']) / trip['osrm_time'].replace(0, np.nan) * 100
leg_gap = trip.groupby('num_legs').agg(
    trip_count=('num_legs', 'count'),
    avg_time_gap_pct=('time_gap_pct', 'mean')
)
print("\nDelay gap % by number of legs:\n", leg_gap)

fig, ax = plt.subplots(figsize=(9, 5))
leg_gap['avg_time_gap_pct'].plot(kind='bar', ax=ax, color='#C44E52')
ax.set_title('Avg (Actual-OSRM)/OSRM Time Gap % by Number of Legs in Trip')
ax.set_ylabel('% Gap over OSRM estimate')
ax.set_xlabel('Number of Legs')
plt.tight_layout()
plt.savefig('outputs/10_legs_vs_delay.png', bbox_inches='tight')
plt.close()

print("\nAll business insight charts saved.")
