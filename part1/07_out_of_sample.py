from urllib.parse import quote
import pandas as pd
from sqlalchemy import create_engine

engine = create_engine("mysql+pymysql://nba:" + quote("change-this-password") + "@localhost/nba")

SEASON = "2026-27"  # the season 06_rapm.py ran in daily mode

# Each possession with the date of its game
df = pd.read_sql("""
    SELECT possessions.*, games.GAME_DATE
    FROM possessions
    JOIN (SELECT DISTINCT GAME_ID, GAME_DATE FROM team_game_log) AS games
    ON possessions.game_id = games.GAME_ID
""", engine)

# Game IDs of the 2026-27 season contain 26 as digits 4 and 5
df = df[df["game_id"].str[3:5] == SEASON[2:4]]

ratings = pd.read_sql("SELECT * FROM rapm_daily", engine)
baselines = pd.read_sql("SELECT * FROM rapm_daily_baseline", engine)
rating_dates = sorted(baselines["game_date"])

home_columns = ["home1", "home2", "home3", "home4", "home5"]
away_columns = ["away1", "away2", "away3", "away4", "away5"]

squared_error = 0
baseline_squared_error = 0  # predictions without any player information
tested = 0
for date in sorted(df["GAME_DATE"].unique()):
    # Ratings from the previous date with games
    earlier = [d for d in rating_dates if d < date]
    if not earlier:
        continue  # the season's first date has no earlier ratings
    previous = earlier[-1]

    day_ratings = ratings[ratings["game_date"] == previous]
    orapm = dict(zip(day_ratings["player_id"], day_ratings["orapm"]))
    drapm = dict(zip(day_ratings["player_id"], day_ratings["drapm"]))
    baseline = baselines[baselines["game_date"] == previous].iloc[0]

    for possession in df[df["GAME_DATE"] == date].itertuples():
        home = [getattr(possession, c) for c in home_columns]
        away = [getattr(possession, c) for c in away_columns]

        if possession.home_possession == 1:
            offense, defense = home, away
            predicted = baseline["season_coef"] + baseline["home_coef"]
        else:
            offense, defense = away, home
            predicted = baseline["season_coef"]

        # The baseline prediction uses only the season coefficient and home-court advantage
        baseline_squared_error += (possession.points - predicted) ** 2

        # Players without a rating yet count as 0, i.e. average
        for player in offense:
            predicted += orapm.get(player, 0)
        for player in defense:
            predicted += drapm.get(player, 0)

        squared_error += (possession.points - predicted) ** 2
        tested += 1

print(f"Sum of squared errors over {tested} possessions: RAPM {squared_error:.1f}, baseline {baseline_squared_error:.1f}")
