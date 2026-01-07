import pandas as pd

# Load data
data = pd.read_csv('processed_data.csv')

# Drop unused columns
data.drop([
    'street', 'city', 'zip', 'lat', 'long', 'job', 'dob', 'trans_num',
    'unix_time', 'merch_lat', 'merch_long', 'merch_zipcode',
    'trans_date_trans_time'
], axis=1, inplace=True)

# Convert transaction time
data['transaction_time'] = pd.to_datetime(
    data['transaction_time'],
    format='%Y-%m-%d %H:%M:%S'
)

# Bin time of day
time_bins = [0, 6, 12, 18, 24]
time_labels = ['00:00-06:00', '06:00-12:00', '12:00-18:00', '18:00-24:00']
data['time_of_day_bin'] = pd.cut(
    data['transaction_time'].dt.hour,
    bins=time_bins,
    labels=time_labels,
    right=False
)
data.drop(['transaction_time'], axis=1, inplace=True)

# Bin transaction amount
amount_bins = [0, 50, 100, 500, 1000, float('inf')]
amount_labels = ['0-50', '50-100', '100-500', '500-1000', '1000+']
data['amount_bin'] = pd.cut(
    data['amt'],
    bins=amount_bins,
    labels=amount_labels,
    right=False
)
data.drop(['amt'], axis=1, inplace=True)

# Bin city population
city_pop_bins = [0, 10000, 50000, 250000, float('inf')]
city_pop_labels = ['0-10000', '10000-50000', '50000-250000', '250000-1000000+']
data['city_pop_bin'] = pd.cut(
    data['city_pop'],
    bins=city_pop_bins,
    labels=city_pop_labels,
    right=False
)
data.drop(['city_pop'], axis=1, inplace=True)

# Save processed data
data.to_csv('processed_data_a.csv', index=False)
