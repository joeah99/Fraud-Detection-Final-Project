import pandas as pd
import numpy as np

# Load data
data = pd.read_csv("credit_card_transactions.csv")

# Check for missing values
missing_values = data.isnull().sum()
print("Missing values in each column:\n", missing_values)

# Print a sample of rows with missing values
cols_with_missing = missing_values[missing_values > 0].index
if len(cols_with_missing) > 0:
    print(
        "Sample of data with missing values:\n",
        data[cols_with_missing].sample(5, random_state=42)
    )

# Drop rows with missing values
data.dropna(inplace=True)

# Drop unused columns
data.drop(
    ['index', 'first', 'last', 'merchant', 'cc_num'],
    axis=1,
    inplace=True
)

# Convert transaction date to datetime
data['transaction_time'] = pd.to_datetime(
    data['trans_date_trans_time'],
    format='%Y-%m-%d %H:%M:%S'
)

# Remove special characters
data = data.replace("'", "", regex=True)
data = data.replace('"', "", regex=True)
data = data.replace(',', "", regex=True)

# Save processed dataset
data.to_csv("processed_data.csv", index=False)
print("Processed data saved to 'processed_data.csv'")
