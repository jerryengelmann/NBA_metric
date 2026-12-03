from urllib.parse import quote
import time
import pandas as pd
from nba_api.stats.endpoints import playbyplayv3
from sqlalchemy import create_engine, inspect

engine = create_engine("mysql+pymysql://nba:" + quote("change-this-password") + "@localhost/nba")

game_ids = pd.read_sql("SELECT DISTINCT GAME_ID FROM team_game_log", engine)["GAME_ID"]

# Skip games that are already in the table
if inspect(engine).has_table("play_by_play"):
    existing = pd.read_sql("SELECT DISTINCT gameId FROM play_by_play", engine)["gameId"]
    game_ids = game_ids[~game_ids.isin(existing)]

for game_id in game_ids:
    try:
        df = playbyplayv3.PlayByPlayV3(game_id=game_id).play_by_play.get_data_frame()
    except Exception as error:
        print(f"Failed for game {game_id}, the next run retries it: {error}")
        continue
    df.to_sql("play_by_play", engine, if_exists="append", index=False)
    print(f"Wrote {len(df)} rows for game {game_id}")
    time.sleep(1)  # pause between requests
