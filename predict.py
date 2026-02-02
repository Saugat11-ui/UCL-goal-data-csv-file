import pandas as pd
from sklearn.linear_model import LogisticRegression

# Load CSV
csv_path = "/Users/saugatgiri/Desktop/ML FOR UCL/data.csv"
df = pd.read_csv(csv_path)

# Split past and upcoming matches
past = df[df["FT_Score"] != "TBD"].copy()       # Already played matches
upcoming = df[df["FT_Score"] == "TBD"].copy()   # Matches to predict

# Train only on past matches
past["total_goals_1h"] = past["HTHG"] + past["HTAG"]
past["over_0_5_1H"] = (past["total_goals_1h"] >= 1).astype(int)
past["over_1_0_1H"] = (past["total_goals_1h"] >= 2).astype(int)

X_train = past[["total_goals_1h"]]

model_0_5 = LogisticRegression().fit(X_train, past["over_0_5_1H"])
model_1_0 = LogisticRegression().fit(X_train, past["over_1_0_1H"])

# Prepare upcoming matches for prediction
# Fill HTHG and HTAG with 0 since match hasn't started
upcoming["HTHG"] = upcoming["HTHG"].fillna(0)
upcoming["HTAG"] = upcoming["HTAG"].fillna(0)
upcoming["total_goals_1h"] = upcoming["HTHG"] + upcoming["HTAG"]

X_upcoming = upcoming[["total_goals_1h"]]

# Predict probabilities
upcoming["prob_over_0_5"] = model_0_5.predict_proba(X_upcoming)[:,1]
upcoming["prob_under_0_5"] = 1 - upcoming["prob_over_0_5"]
upcoming["prob_over_1_0"] = model_1_0.predict_proba(X_upcoming)[:,1]
upcoming["prob_under_1_0"] = 1 - upcoming["prob_over_1_0"]

# Display results neatly
print("=== Upcoming Matches Predictions ===")
print(upcoming[[
    "match_id","date","home_team","away_team",
    "prob_over_0_5","prob_under_0_5",
    "prob_over_1_0","prob_under_1_0"
]])
