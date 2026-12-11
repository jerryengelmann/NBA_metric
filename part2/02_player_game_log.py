from urllib.parse import quote
import pandas as pd
from nba_api.stats.endpoints import leaguegamelog
from sqlalchemy import create_engine, inspect

engine = create_engine("mysql+pymysql://nba:" + quote("change-this-password") + "@localhost/nba")

# The seasons to download, named by the year they end: 2027 is 2026-27
SEASONS = [2026, 2027]

def season_name(season):
    # The name nba.com uses: 2027 is "2026-27"
    return f"{season - 1}-{str(season)[2:]}"

def main():
    # One row per player and game: his box score. "P" asks for players instead of teams.
    df = pd.concat([
        leaguegamelog.LeagueGameLog(season=season_name(season), player_or_team_abbreviation="P").get_data_frames()[0]
        for season in SEASONS
    ])

    # Only keep games that aren't in the table yet
    if inspect(engine).has_table("player_game_log"):
        existing = pd.read_sql("SELECT DISTINCT GAME_ID FROM player_game_log", engine)["GAME_ID"]
        df = df[~df["GAME_ID"].isin(existing)]

    df.to_sql("player_game_log", engine, if_exists="append", index=False)
    print(f"Wrote {len(df)} rows to player_game_log")

main()
