import pandas as pd


# Load Elo dataset
df = pd.read_csv("data/processed/elo_results.csv")

df["date"] = pd.to_datetime(df["date"])
df = df.sort_values("date")


# Initialize stats
teams = set(df["home_team"]).union(set(df["away_team"]))

stats = {
    team: {
        "matches": 0,
        "wins": 0,
        "goals_for": 0,
        "goals_against": 0,
        "elo": 1500,
        "form": []
    }
    for team in teams
}


# Helper Elo function
def expected(r1, r2):
    return 1 / (1 + 10 ** ((r2 - r1) / 400))

K = 20


# Build stats over time
for _, row in df.iterrows():

    home = row["home_team"]
    away = row["away_team"]

    home_score = row["home_score"]
    away_score = row["away_score"]


    # update goals
    stats[home]["goals_for"] += home_score
    stats[home]["goals_against"] += away_score

    stats[away]["goals_for"] += away_score
    stats[away]["goals_against"] += home_score


    # match result
    if home_score > away_score:
        home_result = 1
        away_result = 0
    elif home_score < away_score:
        home_result = 0
        away_result = 1
    else:
        home_result = 0.5
        away_result = 0.5


    # update form
    stats[home]["form"].append(home_result)
    stats[away]["form"].append(away_result)

    stats[home]["form"] = stats[home]["form"][-5:]
    stats[away]["form"] = stats[away]["form"][-5:]

  
    # Elo update
    home_elo = stats[home]["elo"]
    away_elo = stats[away]["elo"]

    exp_home = expected(home_elo, away_elo)
    exp_away = 1 - exp_home

    stats[home]["elo"] += K * (home_result - exp_home)
    stats[away]["elo"] += K * (away_result - exp_away)

  
    # match counters

    stats[home]["matches"] += 1
    stats[away]["matches"] += 1


# Final feature function
def get_team_features(team):

    s = stats[team]

    form = sum(s["form"]) / len(s["form"]) if s["form"] else 0.5

    attack = s["goals_for"] / s["matches"] if s["matches"] > 0 else 1
    defense = s["goals_against"] / s["matches"] if s["matches"] > 0 else 1

    return {
        "elo": s["elo"],
        "form": form,
        "attack": attack,
        "defense": defense
    }


# Example
print(get_team_features("France"))