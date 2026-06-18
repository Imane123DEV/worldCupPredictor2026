import joblib
import numpy as np
import random


# Load model
model = joblib.load("src/worldcup_final_model.pkl")


# Example teams (you will expand later)
teams = [
    "France", "Brazil", "Argentina", "Morocco",
    "Spain", "Germany", "Portugal", "England"
]



# Fake feature generator (replace later with real features)
def create_match_features(team1, team2):

    # simple placeholder values
    return np.array([[
        random.randint(1500, 2000),  # home_elo
        random.randint(1500, 2000),  # away_elo
        random.randint(-200, 200),   # elo_diff
        random.random(),             # home_form
        random.random(),             # away_form
        0                            # neutral
    ]])


# Predict match winner
def predict_match(t1, t2):

    x = create_match_features(t1, t2)

    proba = model.predict_proba(x)[0]

    return proba  # [home, draw, away]


# Simulate tournament
def simulate_tournament():

    current_teams = teams.copy()
    random.shuffle(current_teams)

    while len(current_teams) > 1:

        next_round = []

        for i in range(0, len(current_teams), 2):

            t1 = current_teams[i]
            t2 = current_teams[i+1]

            proba = predict_match(t1, t2)

            result = np.argmax(proba)

            if result == 0:
                winner = t1
            elif result == 2:
                winner = t2
            else:
                winner = random.choice([t1, t2])

            next_round.append(winner)

        current_teams = next_round

    return current_teams[0]


# Run Monte Carlo simulation
def run_simulation(n=1000):

    winners = {}

    for _ in range(n):

        winner = simulate_tournament()

        winners[winner] = winners.get(winner, 0) + 1

    # normalize
    for team in winners:
        winners[team] /= n

    return winners


# Run
results = run_simulation(1000)

print("World Cup Winning Probabilities:")
for team, prob in sorted(results.items(), key=lambda x: x[1], reverse=True):
    print(team, ":", round(prob * 100, 2), "%")