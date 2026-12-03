from urllib.parse import quote
import pandas as pd
from nba_api.stats.endpoints import leaguegamelog
from sqlalchemy import create_engine, inspect

engine = create_engine("mysql+pymysql://nba:" + quote("change-this-password") + "@localhost/nba")

df = leaguegamelog.LeagueGameLog(season="2026-27").get_data_frames()[0]

# Only keep games that aren't in the table yet
if inspect(engine).has_table("team_game_log"):
    existing = pd.read_sql("SELECT DISTINCT GAME_ID FROM team_game_log", engine)["GAME_ID"]
    df = df[~df["GAME_ID"].isin(existing)]

df.to_sql("team_game_log", engine, if_exists="append", index=False)
print(f"Wrote {len(df)} rows to team_game_log")
