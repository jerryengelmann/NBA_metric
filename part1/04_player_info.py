from urllib.parse import quote
import time
import pandas as pd
from nba_api.stats.endpoints import commonplayerinfo
from sqlalchemy import create_engine, inspect

engine = create_engine("mysql+pymysql://nba:" + quote("change-this-password") + "@localhost/nba")

player_ids = pd.read_sql("SELECT DISTINCT PERSON_ID FROM game_rotation", engine)["PERSON_ID"]

# Skip players that are already in the table
if inspect(engine).has_table("player_info"):
    existing = pd.read_sql("SELECT DISTINCT PERSON_ID FROM player_info", engine)["PERSON_ID"]
    player_ids = player_ids[~player_ids.isin(existing)]

for player_id in player_ids:
    try:
        df = commonplayerinfo.CommonPlayerInfo(player_id=player_id).common_player_info.get_data_frame()
    except Exception as error:
        print(f"Failed for player {player_id}, the next run retries it: {error}")
        continue
    df.to_sql("player_info", engine, if_exists="append", index=False)
    print(f"Wrote player {player_id}")
    time.sleep(1)  # pause between requests
