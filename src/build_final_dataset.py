import pandas as pd


# Load Elo dataset
df = pd.read_csv("data/processed/elo_results.csv")

df["date"] = pd.to_datetime(df["date"])
df = df.sort_values("date")


# Build simple rolling form (last 5 matches)
form_history = {}

home_form = []
away_form = []

def compute_form(team):
    if team not in form_history:
        return 0.5

    last5 = form_history[team][-5:]
    if len(last5) == 0:
        return 0.5

    return sum(last5) / len(last5)


# Build dataset
for _, row in df.iterrows():

    home = row["home_team"]
    away = row["away_team"]

    hf = compute_form(home)
    af = compute_form(away)

    home_form.append(hf)
    away_form.append(af)

    # Result
    if row["home_score"] > row["away_score"]:
        home_win = 1
        away_win = 0
    elif row["home_score"] < row["away_score"]:
        home_win = 0
        away_win = 1
    else:
        home_win = 0.5

    # Update form history
    if home not in form_history:
        form_history[home] = []
    if away not in form_history:
        form_history[away] = []

    form_history[home].append(home_win)
    form_history[away].append(away_win)


# Add features
df["home_form"] = home_form
df["away_form"] = away_form

# Elo features already exist:
# home_elo, away_elo, elo_diff


# Final feature set (VERY IMPORTANT)
final_features = [
    "home_elo",
    "away_elo",
    "elo_diff",
    "home_form",
    "away_form",
    "neutral"
]

target = "result"

dataset = df[final_features + [target]].dropna()


# Save final dataset
dataset.to_csv("data/processed/final_dataset.csv", index=False)

print("Final dataset shape:", dataset.shape)
print(dataset.head())