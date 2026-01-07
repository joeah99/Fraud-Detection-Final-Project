import pandas as pd

# Load dataset
data = pd.read_csv('fraudTrain.csv', engine='python')

# Drop unused columns
columns_to_drop = ['merchant', 'job']
data = data.drop(columns=columns_to_drop)

# Convert transaction time column to datetime
data['trans_date_trans_time'] = pd.to_datetime(
    data['trans_date_trans_time'],
    errors='coerce'
)

# Extract hour of transaction
data['transaction_hour'] = data['trans_date_trans_time'].dt.hour

# Drop original datetime column
data = data.drop(columns=['trans_date_trans_time'])

# Save cleaned dataset
data.to_csv('new_cleaned_fraud.csv', index=False)
