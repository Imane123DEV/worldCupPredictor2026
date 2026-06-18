import pandas as pd

# ----------------------------
# Load clean match data
# ----------------------------
df = pd.read_csv("data/processed/clean_results.csv")

df["date"] = pd.to_datetime(df["date"])
df = df.sort_values("date")

# ----------------------------
# Initialize Elo ratings
# ----------------------------
teams = set(df["home_team"]).union(set(df["away_team"]))

elo = {team: 1500 for team in teams}

K = 20

# ----------------------------
# Elo function
# ----------------------------
def expected(r1, r2):
    return 1 / (1 + 10 ** ((r2 - r1) / 400))

# ----------------------------
# Store results
# ----------------------------
home_elo_list = []
away_elo_list = []
elo_diff_list = []

# ----------------------------
# Process matches
# ----------------------------
for _, row in df.iterrows():

    home = row["home_team"]
    away = row["away_team"]

    home_elo = elo[home]
    away_elo = elo[away]

    # save BEFORE update
    home_elo_list.append(home_elo)
    away_elo_list.append(away_elo)
    elo_diff_list.append(home_elo - away_elo)

    # match result
    if row["home_score"] > row["away_score"]:
        home_score, away_score = 1, 0
    elif row["home_score"] < row["away_score"]:
        home_score, away_score = 0, 1
    else:
        home_score, away_score = 0.5, 0.5

    # update Elo
    exp_home = expected(home_elo, away_elo)
    exp_away = 1 - exp_home

    elo[home] += K * (home_score - exp_home)
    elo[away] += K * (away_score - exp_away)

# ----------------------------
# Add to dataframe
# ----------------------------
df["home_elo"] = home_elo_list
df["away_elo"] = away_elo_list
df["elo_diff"] = elo_diff_list

# ----------------------------
# Save dataset
# ----------------------------
import os
os.makedirs("data/processed", exist_ok=True)

df.to_csv("data/processed/elo_results.csv", index=False)

print("✔ elo_results.csv created successfully")