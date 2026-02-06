*Sports Analysis And Prediction Using Random Forest Classifier*

Sports Analysis and Prediction using Random Forest Classifier plays a crucial role in modern sports by transforming complex data into actionable insights that enhance performance, strategy, and decision-making. It helps coaches and analysts evaluate player efficiency, predict match outcomes, prevent injuries, and identify new talent through data-driven approaches . The Random Forest model, known for its high accuracy and ability to handle nonlinear and noisy data, combines multiple decision trees to deliver reliable predictions.

It Mainly Focuses on:-

• Analysed sports datasets to evaluate player performance and match outcomes

• Applied Random Forest models after performing exploratory data analysis

• Improved understanding of real-world use of analytics in sports and performance evaluation

*CODE*

import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error
df1 = pd.read_csv(r"C:\Users\PUSHKARAJ\Downloads\6 th sem\2022-2023.csv")
df2 = pd.read_csv(r"C:\Users\PUSHKARAJ\Downloads\6 th sem\2023-2024.csv")
df3 = pd.read_csv(r"C:\Users\PUSHKARAJ\Downloads\6 th sem\2024-2025.csv")
df = pd.concat([df1, df2, df3], ignore_index=True)
features = [
    "now_cost", "position", "team", "clean_sheets_per_90", "expected_assists_per_90",
    "goals_conceded_per_90", "ict_index", "influence_rank_type", "threat_rank_type"
]
target = "total_points"
df = df.dropna(subset=[target])
le_position = LabelEncoder()
le_team = LabelEncoder()
df["position"] = le_position.fit_transform(df["position"])
df["team"] = le_team.fit_transform(df["team"])
df.fillna(df.median(numeric_only=True), inplace=True)
X = df[features]
y = df[target]
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)
-#TRAINING THE MODEL
model = RandomForestRegressor(n_estimators=100, random_state=42)
model.fit(X_train_scaled, y_train)
y_pred = model.predict(X_test_scaled)
mae = mean_absolute_error(y_test, y_pred)
print(f"Mean Absolute Error: {mae:.2f}")
latest_season_df = df3.copy()
latest_season_df["position"] = le_position.transform(latest_season_df["position"])
latest_season_df["team"] = le_team.transform(latest_season_df["team"])
latest_season_df.fillna(df.median(numeric_only=True), inplace=True)
X_latest = scaler.transform(latest_season_df[features])
latest_season_df["predicted_total_points"] = model.predict(X_latest)
latest_season_df["team"] = le_team.inverse_transform(latest_season_df["team"])
latest_season_df["position"] = le_position.inverse_transform(latest_season_df["position"])
top_10_list = []
for team_name, group in latest_season_df.groupby("team"):
    top_10 = group.nlargest(10, "predicted_total_points")
    top_10["team"] = team_name  # manually set team name
    top_10_list.append(top_10)
top_10_per_team = pd.concat(top_10_list).reset_index(drop=True)
top_10_per_team = top_10_per_team[["team", "name", "position", "predicted_total_points"]]
#TOP 10 TEAMS OF LEAGUE 
print("\nTop 10 Players for Each Team:")
print(top_10_per_team[["team", "name", "position", "predicted_total_points"]])
pd.set_option('display.max_columns', None)
pd.set_option('display.expand_frame_repr', False)
pd.set_option('display.width', 1000)
-# TOP 10 PLAYERS OF LEAGUE
top_10_players = latest_season_df.sort_values(by="predicted_total_points", ascending=False).head(10)
print("\nTop 10 Predicted Players of the League:")
print(top_10_players[["team", "name", "position", "predicted_total_points"]])
-# ENTER PLAYER NAME
player_name = input("\nEnter Player Name: ")
-# PLAYERS PREDICTION 
player_row = latest_season_df[latest_season_df["name"].str.lower() == player_name.lower()]
if not player_row.empty:
    print(f"\nPredicted Performance for {player_name}:")
    print(player_row[["name", "team", "position", "total_points", "predicted_total_points"]])
else:
    print("\nPlayer not found in the latest season data.")
