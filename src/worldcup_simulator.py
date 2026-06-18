import numpy as np
import joblib

from src.team_features import get_team_features


# Load trained model
model = joblib.load("src/worldcup_final_model.pkl")


# Feature builder (REAL DATA)
def build_features(team1, team2):

    t1 = get_team_features(team1)
    t2 = get_team_features(team2)

    elo_diff = t1["elo"] - t2["elo"]

    return np.array([[
        t1["elo"],
        t2["elo"],
        elo_diff,
        t1["form"],
        t2["form"],
        0  # neutral (World Cup)
    ]])


# Predict match
def predict_match(team1, team2):

    x = build_features(team1, team2)

    proba = model.predict_proba(x)[0]

    return proba


# Decide winner
def get_winner(team1, team2):

    proba = predict_match(team1, team2)

    result = np.argmax(proba)

    if result == 0:
        return team1
    elif result == 2:
        return team2
    else:
        # draw → slight advantage to higher Elo
        t1 = get_team_features(team1)["elo"]
        t2 = get_team_features(team2)["elo"]

        return team1 if t1 >= t2 else team2


# Knockout simulation
def knockout_stage(teams):

    round_names = ["RO16", "QF", "SF", "FINAL"]

    for r in round_names:

        print("\n", "🔥", r)

        next_round = []

        for i in range(0, len(teams), 2):

            t1 = teams[i]
            t2 = teams[i + 1]

            winner = get_winner(t1, t2)

            print(t1, "vs", t2, "→", winner)

            next_round.append(winner)

        teams = next_round

    return teams[0]

# Example tournament (simplified)
if __name__ == "__main__":

    teams = [
        "France", "Brazil", "Argentina", "Morocco",
        "Spain", "Germany", "Portugal", "England"
    ]

    import random
    random.shuffle(teams)

    winner = knockout_stage(teams)

    print("\n WORLD CUP WINNER:", winner)