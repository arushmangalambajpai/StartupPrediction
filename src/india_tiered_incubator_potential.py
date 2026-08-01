```python
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error, r2_score
import matplotlib.pyplot as plt
import seaborn as sns
import gspread
from oauth2client.service_account import ServiceAccountCredentials

# Function to classify districts into tiers
def classify_tier(row):
    pop_density = row['Population']  # Updated to 'Population'
    msme = row['MSME']
    if pop_density > 2000 and msme > 40000:
        return 'Tier-1'
    elif (pop_density >= 500 and pop_density <= 2000) or (msme >= 10000 and msme <= 40000):
        return 'Tier-2'
    else:
        return 'Tier-3'

# UP dataset (43 districts with 4 features + target)
up_data = {
    'District': ['G.B.Nagar', 'Lucknow', 'Ghaziabad', 'Kanpur Nagar', 'Varanasi', 'Agra', 'Meerut', 'Prayagraj', 
                'Gorakhpur', 'Bareilly', 'Moradabad', 'Saharanpur', 'Jhansi', 'Aligarh', 'Mathura', 'Auraiya', 
                'Muzaffarnagar', 'Bulandshahr', 'Ayodhya', 'Mirzapur', 'Sitapur', 'Jalaun', 'Badaun', 
                'Sant Kabir Nagar', 'Hamirpur', 'Kaushambi', 'Sant Ravidas Nagar', 'Shamli', 'Sambhal', 'Amroha', 
                'Bahraich', 'Farrukhabad', 'Chitrakoot', 'Amethi', 'Lalitpur', 'Mau', 'Mahoba', 'Etah', 
                'Ambedkar Nagar', 'Kasganj', 'Siddharth Nagar', 'Shrawasti', 'Balrampur'],
    'College': [180, 338, 176, 202, 255, 214, 301, 450, 181, 133, 102, 139, 98, 157, 160, 72, 81, 
                104, 217, 97, 113, 88, 52, 79, 70, 91, 30, 24, 45, 91, 52, 77, 34, 38, 40, 181, 
                26, 116, 165, 44, 50, 12, 24],
    'MSME': [37658, 39411, 48613, 45359, 46061, 49246, 43807, 21765, 20099, 27222, 30663, 26968, 
             11828, 30987, 24722, 4756, 17211, 17593, 9023, 10881, 8907, 5862, 9139, 6243, 3017, 
             4406, 11120, 6915, 9220, 8363, 6406, 6630, 2941, 6188, 4909, 13473, 3097, 7056, 
             13134, 3773, 5060, 2273, 1027],
    'Population': [1285, 1815, 3970, 1452, 2395, 1093, 1345, 1086, 1337, 1080, 1284, 939, 
                   398, 1007, 763, 684, 1034, 775, 1056, 567, 781, 370, 712, 1042, 275, 
                   899, 1556, 1091, 872, 818, 666, 864, 308, 1101, 243, 1288, 279, 730, 
                   1020, 735, 884, 682, 642],
    'Literacy Rate': [80.12, 77.29, 78.07, 79.65, 75.6, 71.58, 72.84, 72.32, 70.83, 58.49, 56.77, 
                      70.49, 75.05, 67.52, 70.36, 78.95, 69.12, 68.88, 68.73, 68.48, 61.12, 73.75, 
                      51.29, 66.72, 68.77, 61.28, 71.06, 68.17, 49.51, 63.84, 49.36, 69.04, 65.05, 
                      69.0, 63.52, 73.09, 65.27, 70.81, 72.23, 61.02, 59.25, 46.74, 49.51],
    'Startups Recognised': [2718, 1410, 1241, 405, 302, 279, 227, 207, 156, 121, 100, 89, 87, 83, 
                            79, 69, 53, 44, 33, 29, 13, 13, 12, 12, 11, 11, 11, 10, 10, 10, 10, 
                            9, 8, 8, 7, 7, 6, 5, 4, 3, 3, 2, 2]
}

# Load India data (uncomment ONE of the following options)

# Option 1: Google Sheet (fix headers first)
scope = ['https://spreadsheets.google.com/feeds', 'https://www.googleapis.com/auth/drive']
creds = ServiceAccountCredentials.from_json_keyfile_name('credentials.json', scope)
client = gspread.authorize(creds)
sheet = client.open_by_url('https://docs.google.com/spreadsheets/d/1sUWAk8rWoNXxD7YEDrG4JCGk2OzX8i8wUmd1PJuwaBs/edit?gid=2014472216').worksheet('MAIN')
india_data = sheet.get_all_records(expected_headers=['District', 'College', 'MSME', 'Population', 'Literacy Rate'])
india_df = pd.DataFrame(india_data)

# Option 2: CSV (recommended for simplicity)
# india_df = pd.read_csv('india_data.csv')
# required_columns = ['District', 'College', 'MSME', 'Population', 'Literacy Rate']
# india_df = india_df[required_columns]

# Predefined tier-1 districts to exclude
tier1_districts = [
    'Delhi', 'New Delhi', 'North Delhi', 'South Delhi', 'East Delhi', 'West Delhi',
    'Gurugram', 'Gurgaon', 'Noida', 'Greater Noida', 'Bangalore Urban', 'Bengaluru',
    'Mumbai', 'Mumbai Suburban', 'Pune', 'Hyderabad', 'Chennai', 'Ahmedabad', 'Kolkata'
]

# Apply tier classification
india_df['Tier'] = india_df.apply(classify_tier, axis=1)

# Create UP DataFrame
up_df = pd.DataFrame(up_data)

# Define features
features = ['College', 'MSME', 'Population', 'Literacy Rate']  # Updated to match your columns
target = 'Startups Recognised'

# Prepare UP data
X_up = up_df[features]
y_up = up_df[target]

# Scale features
scaler = StandardScaler()
X_up_scaled = scaler.fit_transform(X_up)

# Split UP data for evaluation
X_train, X_test, y_train, y_test = train_test_split(X_up_scaled, y_up, test_size=0.2, random_state=42)

# Train Random Forest Regressor
rf_model = RandomForestRegressor(n_estimators=100, random_state=42)
rf_model.fit(X_train, y_train)

# Evaluate on UP test set
y_pred = rf_model.predict(X_test)
mse = mean_squared_error(y_test, y_pred)
r2 = r2_score(y_test, y_pred)
print(f'Mean Squared Error (UP Test Set): {mse:.2f}')
print(f'R² Score (UP Test Set): {r2:.2f}')

# Predict startups for UP data (for reference)
up_df['Predicted Startups'] = rf_model.predict(scaler.transform(X_up))

# Predict startups for India data
X_india = india_df[features]
X_india_scaled = scaler.transform(X_india)
india_df['Predicted Startups'] = rf_model.predict(X_india_scaled)

# Filter tier-2 and tier-3 districts
india_potential = india_df[~india_df['District'].isin(tier1_districts) & india_df['Tier'].isin(['Tier-2', 'Tier-3'])]

# Rank by predicted startups
india_ranked = india_potential[['District', 'Tier', 'Predicted Startups'] + features]  # Removed 'State'
india_ranked = india_ranked.sort_values(by='Predicted Startups', ascending=False)

# Feature importance
feature_importance = pd.DataFrame({
    'Feature': features,
    'Importance': rf_model.feature_importances_
}).sort_values(by='Importance', ascending=False)

# Save results
up_df[['District', 'Predicted Startups', 'Startups Recognised'] + features].to_csv('up_predictions.csv', index=False)
india_ranked.to_csv('india_tier2_tier3_potential.csv', index=False)
feature_importance.to_csv('feature_importance_tiered.csv', index=False)

# Visualize top 10 tier-2/tier-3 districts
plt.figure(figsize=(12, 6))
sns.barplot(x='Predicted Startups', y='District', hue='Tier', data=india_ranked.head(10))
plt.title('Top 10 Tier-2/Tier-3 India Districts for Incubator Potential')
plt.xlabel('Predicted Number of Startups')
plt.ylabel('District')
plt.tight_layout()
plt.savefig('top_tier2_tier3_districts.png')

# Visualize feature importance
plt.figure(figsize=(12, 6))
sns.barplot(x='Importance', y='Feature', data=feature_importance)
plt.title('Feature Importance for Startup Potential Prediction')
plt.xlabel('Importance')
plt.ylabel('Feature')
plt.tight_layout()
plt.savefig('feature_importance_tiered.png')

# Display top 5 tier-2/tier-3 districts
print("\nTop 5 Tier-2/Tier-3 India Districts for Incubator Potential:")
print(india_ranked.head(5)[['District', 'Tier', 'Predicted Startups', 'College', 'MSME', 'Literacy Rate']])

# Display top 5 UP districts for reference
up_df['Potential Gap'] = up_df['Predicted Startups'] - up_df['Startups Recognised']
up_potential = up_df[up_df['Startups Recognised'] < 100][['District', 'Potential Gap', 'Predicted Startups', 'Startups Recognised'] + features]
up_potential = up_potential.sort_values(by='Potential Gap', ascending=False)
print("\nTop 5 UP Districts with High Potential (Low Actual Startups, for Reference):")
print(up_potential.head(5)[['District', 'Potential Gap', 'Predicted Startups', 'Startups Recognised', 'MSME', 'Literacy Rate']])

# Display feature importance
print("\nFeature Importance:")
print(feature_importance)
```