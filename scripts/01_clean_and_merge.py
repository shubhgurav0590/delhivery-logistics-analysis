"""
Delhivery Logistics Data - Cleaning, Merging & Feature Engineering
Step 1: Load, handle missing values, parse location fields, merge scan-level
rows into leg-level and then trip-level records.
"""
import pandas as pd
import numpy as np

pd.set_option('display.max_columns', None)
pd.set_option('display.width', 200)

df = pd.read_csv('delhivery_data.csv')
print(f"Raw shape: {df.shape}")

# ---------------------------------------------------------------
# 1. Basic type conversions
# ---------------------------------------------------------------
datetime_cols = ['trip_creation_time', 'od_start_time', 'od_end_time', 'cutoff_timestamp']
for c in datetime_cols:
    df[c] = pd.to_datetime(df[c], format='mixed')

df['data'] = df['data'].astype('category')
df['route_type'] = df['route_type'].astype('category')

# ---------------------------------------------------------------
# 2. Missing value handling
# ---------------------------------------------------------------
# source_name / destination_name have ~293 / ~261 missing (< 0.2% of rows).
# Since source_center / destination_center (the IDs) are always present and
# unique per location, we can't reliably reverse-engineer the name from the ID
# for a handful of centers not seen elsewhere. We check coverage below.
missing_src = df[df['source_name'].isna()]['source_center'].unique()
missing_dst = df[df['destination_name'].isna()]['destination_center'].unique()

# try to backfill missing names using other rows that share the same center ID
src_map = df.dropna(subset=['source_name']).drop_duplicates('source_center').set_index('source_center')['source_name']
dst_map = df.dropna(subset=['destination_name']).drop_duplicates('destination_center').set_index('destination_center')['destination_name']

df['source_name'] = df['source_name'].fillna(df['source_center'].map(src_map))
df['destination_name'] = df['destination_name'].fillna(df['destination_center'].map(dst_map))

print(f"\nAfter backfill by center ID -> remaining missing source_name: {df['source_name'].isna().sum()}, "
      f"destination_name: {df['destination_name'].isna().sum()}")

# any still missing (center ID never seen elsewhere with a name) -> drop those rows
before = len(df)
df = df.dropna(subset=['source_name', 'destination_name'])
print(f"Dropped {before - len(df)} rows with unrecoverable missing location names ({(before-len(df))/before*100:.3f}%)")

# ---------------------------------------------------------------
# 3. Parse source_name / destination_name -> city, place, code, state
# ---------------------------------------------------------------
def parse_location(name):
    if pd.isna(name):
        return pd.Series([np.nan, np.nan, np.nan, np.nan])
    name = name.strip()
    if '(' in name and ')' in name:
        main, state = name.split('(', 1)
        state = state.replace(')', '').strip()
    else:
        main, state = name, np.nan
    parts = main.strip().split('_')
    city = parts[0] if len(parts) >= 1 else np.nan
    code = parts[-1] if len(parts) >= 2 else np.nan
    place = '_'.join(parts[1:-1]) if len(parts) > 2 else (parts[1] if len(parts) == 2 else np.nan)
    return pd.Series([city, place, code, state])

df[['source_city', 'source_place', 'source_code', 'source_state']] = df['source_name'].apply(parse_location)
df[['destination_city', 'destination_place', 'destination_code', 'destination_state']] = df['destination_name'].apply(parse_location)

print("\nSample parsed locations:")
print(df[['source_name','source_city','source_place','source_code','source_state']].drop_duplicates().head(5))

# ---------------------------------------------------------------
# 4. Datetime feature extraction (trip_creation_time)
# ---------------------------------------------------------------
df['trip_creation_month'] = df['trip_creation_time'].dt.month
df['trip_creation_year'] = df['trip_creation_time'].dt.year
df['trip_creation_day'] = df['trip_creation_time'].dt.day
df['trip_creation_hour'] = df['trip_creation_time'].dt.hour
df['trip_creation_weekday'] = df['trip_creation_time'].dt.day_name()

# ---------------------------------------------------------------
# 5. od duration feature
# ---------------------------------------------------------------
df['od_time_diff_min'] = (df['od_end_time'] - df['od_start_time']).dt.total_seconds() / 60

# ---------------------------------------------------------------
# 6. Row merging: Stage 1 - collapse scan rows -> leg level
#    (trip_uuid, source_center, destination_center)
# ---------------------------------------------------------------
leg_agg = df.groupby(['trip_uuid', 'source_center', 'destination_center'], as_index=False).agg(
    data=('data', 'first'),
    route_type=('route_type', 'first'),
    route_schedule_uuid=('route_schedule_uuid', 'first'),
    trip_creation_time=('trip_creation_time', 'first'),
    trip_creation_month=('trip_creation_month', 'first'),
    trip_creation_year=('trip_creation_year', 'first'),
    trip_creation_day=('trip_creation_day', 'first'),
    trip_creation_hour=('trip_creation_hour', 'first'),
    trip_creation_weekday=('trip_creation_weekday', 'first'),
    source_name=('source_name', 'first'),
    source_city=('source_city', 'first'),
    source_state=('source_state', 'first'),
    destination_name=('destination_name', 'first'),
    destination_city=('destination_city', 'first'),
    destination_state=('destination_state', 'first'),
    od_start_time=('od_start_time', 'min'),
    od_end_time=('od_end_time', 'max'),
    od_time_diff_min=('od_time_diff_min', 'first'),
    start_scan_to_end_scan=('start_scan_to_end_scan', 'first'),
    actual_distance_to_destination=('actual_distance_to_destination', 'max'),
    actual_time=('actual_time', 'max'),
    osrm_time=('osrm_time', 'max'),
    osrm_distance=('osrm_distance', 'max'),
    segment_actual_time=('segment_actual_time', 'sum'),
    segment_osrm_time=('segment_osrm_time', 'sum'),
    segment_osrm_distance=('segment_osrm_distance', 'sum'),
)
print(f"\nAfter leg-level merge: {leg_agg.shape[0]} rows (from {df.shape[0]} scan rows)")

# ---------------------------------------------------------------
# 7. Row merging: Stage 2 - collapse legs -> trip level (trip_uuid)
# ---------------------------------------------------------------
trip_agg = leg_agg.sort_values('od_start_time').groupby('trip_uuid', as_index=False).agg(
    data=('data', 'first'),
    route_type=('route_type', 'first'),
    trip_creation_time=('trip_creation_time', 'first'),
    trip_creation_month=('trip_creation_month', 'first'),
    trip_creation_year=('trip_creation_year', 'first'),
    trip_creation_day=('trip_creation_day', 'first'),
    trip_creation_hour=('trip_creation_hour', 'first'),
    trip_creation_weekday=('trip_creation_weekday', 'first'),
    source_center=('source_center', 'first'),
    source_name=('source_name', 'first'),
    source_city=('source_city', 'first'),
    source_state=('source_state', 'first'),
    destination_center=('destination_center', 'last'),
    destination_name=('destination_name', 'last'),
    destination_city=('destination_city', 'last'),
    destination_state=('destination_state', 'last'),
    num_legs=('destination_center', 'count'),
    od_start_time=('od_start_time', 'min'),
    od_end_time=('od_end_time', 'max'),
    od_time_diff_min=('od_time_diff_min', 'sum'),
    start_scan_to_end_scan=('start_scan_to_end_scan', 'sum'),
    actual_distance_to_destination=('actual_distance_to_destination', 'sum'),
    actual_time=('actual_time', 'sum'),
    osrm_time=('osrm_time', 'sum'),
    osrm_distance=('osrm_distance', 'sum'),
    segment_actual_time=('segment_actual_time', 'sum'),
    segment_osrm_time=('segment_osrm_time', 'sum'),
    segment_osrm_distance=('segment_osrm_distance', 'sum'),
)
print(f"After trip-level merge: {trip_agg.shape[0]} rows (unique trips)")

trip_agg.to_csv('trip_level_data.csv', index=False)
leg_agg.to_csv('leg_level_data.csv', index=False)
print("\nSaved: trip_level_data.csv, leg_level_data.csv")
print("\nTrip-level summary stats:")
print(trip_agg[['num_legs','od_time_diff_min','start_scan_to_end_scan','actual_time','osrm_time',
                 'actual_distance_to_destination','osrm_distance']].describe())
