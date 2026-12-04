import re
from urllib.parse import quote
import pandas as pd
from sqlalchemy import create_engine, inspect

engine = create_engine("mysql+pymysql://nba:" + quote("change-this-password") + "@localhost/nba")

# Rows that show which team has the ball
BALL_ACTIONS = ["Made Shot", "Missed Shot", "Free Throw", "Turnover", "Rebound"]

def period_end(period):
    # In tenths of a second, the unit game_rotation uses: 12-minute quarters, 5-minute overtimes
    if period <= 4:
        return period * 7200
    return 28800 + (period - 4) * 3000

def period_start(period):
    return period_end(period) - (7200 if period <= 4 else 3000)

def game_time(period, clock):
    # clock looks like "PT05M23.00S": time left in the period
    minutes, seconds = re.match(r"PT(\d+)M([\d.]+)S", clock).groups()
    return period_end(period) - round((int(minutes) * 60 + float(seconds)) * 10)

def hands_over(row):
    # Made shot, turnover, or a made last free throw (after flagrant free throws, the team keeps the ball)
    if row.actionType in ("Made Shot", "Turnover"):
        return True
    if row.actionType == "Free Throw" and not str(row.description).startswith("MISS"):
        shot = re.search(r"(\d) of (\d)", str(row.subType))
        return shot is not None and shot.group(1) == shot.group(2) and "Flagrant" not in row.subType
    return False

def build_possessions(game_id, pbp, rotation):
    home_team = pbp.loc[pbp["location"] == "h", "teamId"].iloc[0]
    away_team = pbp.loc[pbp["location"] == "v", "teamId"].iloc[0]

    # Technical free throws don't count
    ball_rows = pbp[pbp["actionType"].isin(BALL_ACTIONS) & ~pbp["subType"].str.contains("Technical", na=False)]

    possessions = []
    for period, rows in ball_rows.groupby("period"):
        current = None
        for row in rows.itertuples():
            time = game_time(period, row.clock)

            # Team rebounds and team turnovers have teamId 0 and the team's ID in personId
            team = row.teamId if row.teamId != 0 else row.personId

            if current is None or team != current["team"]:
                if current is not None:
                    # The previous possession ends with the other team's defensive rebound, otherwise with its last row
                    current["end_time"] = time if row.actionType == "Rebound" else current["last_row"]
                current = {"period": period, "team": team, "points": 0}
                possessions.append(current)

            if row.actionType == "Made Shot":
                current["points"] += row.shotValue
            elif row.actionType == "Free Throw" and not str(row.description).startswith("MISS"):
                current["points"] += 1
            current["last_row"] = time

        # The ball changed hands on the period's last row: the other team's possession has no rows
        if hands_over(row):
            current["end_time"] = current["last_row"]
            other_team = away_team if current["team"] == home_team else home_team
            current = {"period": period, "team": other_team, "points": 0}
            possessions.append(current)
        # The period's last possession is still going at the buzzer
        current["last_row"] = period_end(period)
        current["end_time"] = period_end(period)

    rows = []
    for number, p in enumerate(possessions, start=1):
        # Lineup just before the possession's last row (for free throws, that's the foul)
        t = max(p["last_row"] - 1, period_start(p["period"]))
        on_court = rotation[(rotation["IN_TIME_REAL"] <= t) & (rotation["OUT_TIME_REAL"] > t)]
        home = sorted(on_court.loc[on_court["TEAM_ID"] == home_team, "PERSON_ID"])
        away = sorted(on_court.loc[on_court["TEAM_ID"] != home_team, "PERSON_ID"])
        if len(home) != 5 or len(away) != 5:
            return None
        rows.append([game_id, p["period"], number, int(p["team"] == home_team), p["points"], p["end_time"]] + home + away)

    # end_time is in tenths of a second since tip-off, the unit game_rotation uses
    columns = ["game_id", "period", "poss_num", "home_possession", "points", "end_time",
               "home1", "home2", "home3", "home4", "home5",
               "away1", "away2", "away3", "away4", "away5"]
    return pd.DataFrame(rows, columns=columns)

game_ids = pd.read_sql("SELECT DISTINCT gameId FROM play_by_play", engine)["gameId"]

if inspect(engine).has_table("lineups"):
    existing = pd.read_sql("SELECT DISTINCT game_id FROM lineups", engine)["game_id"]
    game_ids = game_ids[~game_ids.isin(existing)]

for game_id in game_ids:
    pbp = pd.read_sql(f"SELECT * FROM play_by_play WHERE gameId = '{game_id}' ORDER BY actionId", engine)
    rotation = pd.read_sql(f"SELECT * FROM game_rotation WHERE GAME_ID = '{game_id}'", engine)

    df = build_possessions(game_id, pbp, rotation)
    if df is None:
        print(f"Skipped game {game_id}: not 5 players per team on every possession")
        continue

    df.to_sql("lineups", engine, if_exists="append", index=False)
    print(f"Wrote {len(df)} possessions for game {game_id}")
