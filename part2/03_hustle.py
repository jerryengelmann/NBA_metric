from urllib.parse import quote
import time
import pandas as pd
from nba_api.stats.endpoints import leaguehustlestatsplayer
from sqlalchemy import create_engine, inspect

engine = create_engine("mysql+pymysql://nba:" + quote("change-this-password") + "@localhost/nba")

# The seasons to download, named by the year they end: 2027 is 2026-27
SEASONS = [2026, 2027]

def season_name(season):
    # The name nba.com uses: 2027 is "2026-27"
    return f"{season - 1}-{str(season)[2:]}"

def dates_to_download():
    # Every date with games in SEASONS that isn't in the table yet.
    # Asking for one date at a time gives one row per player and game, since nobody plays twice on the same date.
    dates = pd.read_sql("SELECT DISTINCT GAME_ID, GAME_DATE FROM team_game_log", engine)
    # Game IDs look like 0022600098: digits 4 and 5 are the year the season starts, so 26 is 2026-27, named 2027
    dates["season"] = 2000 + dates["GAME_ID"].str[3:5].astype(int) + 1
    dates = dates[dates["season"].isin(SEASONS)].drop_duplicates("GAME_DATE").sort_values("GAME_DATE")
    if inspect(engine).has_table("hustle"):
        existing = pd.read_sql("SELECT DISTINCT GAME_DATE FROM hustle", engine)["GAME_DATE"]
        dates = dates[~dates["GAME_DATE"].isin(existing)]
    return dates

def download_date(season, game_date):
    # One date's hustle stats, one row per player
    date = pd.Timestamp(game_date).strftime("%m/%d/%Y")  # the format nba.com uses
    try:
        df = leaguehustlestatsplayer.LeagueHustleStatsPlayer(
            season=season_name(season), per_mode_time="Totals", date_from_nullable=date, date_to_nullable=date,
        ).get_data_frames()[0]
    except Exception as error:
        print(f"Failed for {game_date}, the next run retries it: {error}")
        return
    if df.empty:
        print(f"No rows for {game_date}, the next run retries it")
        return
    df["GAME_DATE"] = game_date
    df.to_sql("hustle", engine, if_exists="append", index=False)
    print(f"Wrote {len(df)} rows for {game_date}")

def main():
    for day in dates_to_download().itertuples():
        download_date(day.season, day.GAME_DATE)
        time.sleep(1)  # pause between requests

main()
