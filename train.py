import pandas as pd

csv_path = "/Users/saugatgiri/Desktop/ML FOR UCL/data.csv"

df = pd.read_csv(csv_path, quotechar='"', sep=",")  # ensure comma separator

# Check columns
print("Columns in the CSV:", df.columns.tolist())

# Select HTHG and HTAG safely
if 'HTHG' in df.columns and 'HTAG' in df.columns:
    df = df[['HTHG', 'HTAG']].dropna()
    # Compute total goals
    df["total_goals_1h"] = df["HTHG"] + df["HTAG"]
    # Create targets
    df["over_0_5_1H"] = (df["total_goals_1h"] >= 1).astype(int)
    df["over_1_0_1H"] = (df["total_goals_1h"] >= 2).astype(int)
    print("Data prepared for prediction!")
else:
    print("Error: 'HTHG' or 'HTAG' columns not found in CSV!")


