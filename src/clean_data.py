import pandas as pd

# Load
df = pd.read_csv("data/raw/results.csv")

#convert date
df['date'] = pd.to_datetime(df['date'])

# Remove missing values
df = df.dropna()

# Remove duplicates
df = df.drop_duplicates()

# Keep modern football only (recommended)
df = df[df['date'] >= '1990-01-01'] 

# create target 
def get_result(row):
    if row['home_score'] > row['away_score']:
        return 0 # Home win
    elif row['home_score'] < row['away_score']:
        return 2 # Away win
    else:
        return 1 # Draw
    
df['result'] = df.apply(get_result, axis=1)

print(df.shape)
print(df["result"].value_counts())

# Save
df.to_csv("data/processed/clean_results.csv", index=False)  