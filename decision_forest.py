import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix

# Load dataset
df = pd.read_csv(
    "processed_data.csv",
    parse_dates=["trans_date_trans_time", "dob"]
)

# Feature engineering
df['hour'] = df['trans_date_trans_time'].dt.hour
df['dayofweek'] = df['trans_date_trans_time'].dt.dayofweek
df['age'] = (df['trans_date_trans_time'] - df['dob']).dt.days // 365

# Drop irrelevant columns
df = df.drop(columns=[
    'trans_date_trans_time', 'dob', 'street', 'city', 'state', 'zip',
    'transaction_time', 'trans_num', 'merch_lat', 'merch_long', 'merch_zipcode'
])

# Split features and target
X = df.drop(columns=['is_fraud'])
y = df['is_fraud']

# Identify column types
categorical_cols = X.select_dtypes(include=['object']).columns.tolist()
numeric_cols = X.select_dtypes(include=['int64', 'float64']).columns.tolist()

# Preprocessing
preprocessor = ColumnTransformer(
    transformers=[
        ('num', StandardScaler(), numeric_cols),
        ('cat', OneHotEncoder(handle_unknown='ignore'), categorical_cols)
    ]
)

# Full pipeline
pipeline = Pipeline(steps=[
    ('preprocessor', preprocessor),
    ('classifier', RandomForestClassifier(
        n_estimators=300,
        class_weight='balanced',
        random_state=42
    ))
])

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    stratify=y,
    test_size=0.3,
    random_state=42
)

# Train model
pipeline.fit(X_train, y_train)
y_pred = pipeline.predict(X_test)

# Confusion matrix
cm = confusion_matrix(y_test, y_pred)
plt.figure(figsize=(6, 4))
sns.heatmap(
    cm,
    annot=True,
    fmt='d',
    cmap='Blues',
    xticklabels=['Not Fraud', 'Fraud'],
    yticklabels=['Not Fraud', 'Fraud']
)
plt.title("Confusion Matrix")
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.tight_layout()
plt.show()

# Classification report
print("📊 Classification Report:")
print(
    classification_report(
        y_test,
        y_pred,
        digits=4,
        target_names=['Not Fraud', 'Fraud']
    )
)

# Feature importance
clf = pipeline.named_steps['classifier']
num_features = numeric_cols
cat_features = pipeline.named_steps['preprocessor'] \
    .transformers_[1][1] \
    .get_feature_names_out(categorical_cols).tolist()

feature_names = num_features + cat_features

importances = pd.Series(
    clf.feature_importances_,
    index=feature_names
).sort_values(ascending=False)

plt.figure(figsize=(8, 6))
sns.barplot(x=importances[:15], y=importances.index[:15])
plt.title("Top 15 Feature Importances")
plt.xlabel("Importance Score")
plt.ylabel("Feature")
plt.tight_layout()
plt.show()
