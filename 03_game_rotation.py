from urllib.parse import quote
import time
import pandas as pd
from nba_api.stats.endpoints import gamerotation
from sqlalchemy import create_engine, inspect

engine = create_engine("mysql+pymysql://nba:" + quote("change-this-password") + "@localhost/nba")

game_ids = pd.read_sql("SELECT DISTINCT GAME_ID FROM team_game_log", engine)["GAME_ID"]

# Skip games that are already in the table
if inspect(engine).has_table("game_rotation"):
    existing = pd.read_sql("SELECT DISTINCT GAME_ID FROM game_rotation", engine)["GAME_ID"]
    game_ids = game_ids[~game_ids.isin(existing)]

for game_id in game_ids:
    try:
        rotation = gamerotation.GameRotation(game_id=game_id)
        df = pd.concat([rotation.home_team.get_data_frame(), rotation.away_team.get_data_frame()])
    except Exception as error:
        print(f"Failed for game {game_id}, the next run retries it: {error}")
        continue
    df.to_sql("game_rotation", engine, if_exists="append", index=False)
    print(f"Wrote {len(df)} rows for game {game_id}")
    time.sleep(1)  # pause between requests
