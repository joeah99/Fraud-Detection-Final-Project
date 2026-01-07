import pandas as pd
from mlxtend.frequent_patterns import apriori, association_rules
from mlxtend.preprocessing import TransactionEncoder

# Load your filtered dataset
data = pd.read_csv('processed_data_a.csv')

# Sample only fraud transactions (optional)
# data = data[data['is_fraud'] == 1]
# data = data[data['state'] == "NE"]
# data = data[data['amount_bin'] != '0-100']

# Drop unused column and sample data
data.drop(['state'], axis=1, inplace=True)
data = data.sample(frac=0.4, random_state=42767)

# Convert every row into a list of "column=value" strings
transactions = data.apply(
    lambda row: [f"{col}={row[col]}" for col in data.columns],
    axis=1
).tolist()

# Encode transactions
te = TransactionEncoder()
te_ary = te.fit(transactions).transform(transactions)
df = pd.DataFrame(te_ary, columns=te.columns_)

# Run Apriori
frequent_itemsets = apriori(df, min_support=0.001, use_colnames=True)

# Generate association rules
rules = association_rules(
    frequent_itemsets,
    metric="confidence",
    min_threshold=0.8
)

# Filter rules involving fraud
a_rules = rules[rules['antecedents'].apply(lambda x: 'is_fraud=1' in x)]
c_rules = rules[rules['consequents'].apply(lambda x: 'is_fraud=1' in x)]

# Sort and save
rules = rules.sort_values(by=['lift'], ascending=False)
print(rules[['antecedents', 'consequents', 'support', 'confidence', 'lift']])

rules[['antecedents', 'consequents', 'support', 'confidence', 'lift']].to_csv(
    'apriori_rules_NE.csv', index=False
)
a_rules[['antecedents', 'consequents', 'support', 'confidence', 'lift']].to_csv(
    'apriori_rules_fraud_implies.csv', index=False
)
c_rules[['antecedents', 'consequents', 'support', 'confidence', 'lift']].to_csv(
    'apriori_rules_fraud_implied.csv', index=False
)
