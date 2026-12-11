from urllib.parse import quote
import time
import pandas as pd
from nba_api.stats.endpoints import leaguedashptdefend
from sqlalchemy import create_engine, inspect

engine = create_engine("mysql+pymysql://nba:" + quote("change-this-password") + "@localhost/nba")

# The seasons to download, named by the year they end: 2027 is 2026-27
SEASONS = [2026, 2027]
CATEGORIES = ["Overall", "3 Pointers", "2 Pointers", "Less Than 6Ft", "Less Than 10Ft", "Greater Than 15Ft"]

def season_name(season):
    # The name nba.com uses: 2027 is "2026-27"
    return f"{season - 1}-{str(season)[2:]}"

def dates_to_download():
    # Every date with games in SEASONS. The defense dashboard has no box score per game.
    # Asking for one date at a time gives one row per player and game, since nobody plays twice on the same date.
    dates = pd.read_sql("SELECT DISTINCT GAME_ID, GAME_DATE FROM team_game_log", engine)
    # Game IDs look like 0022600098: digits 4 and 5 are the year the season starts, so 26 is 2026-27, named 2027
    dates["season"] = 2000 + dates["GAME_ID"].str[3:5].astype(int) + 1
    return dates[dates["season"].isin(SEASONS)].drop_duplicates("GAME_DATE").sort_values("GAME_DATE")

def already_downloaded():
    # The (date, category) pairs that are already in the table
    if not inspect(engine).has_table("defense_dashboard"):
        return set()
    existing = pd.read_sql("SELECT DISTINCT GAME_DATE, DEFENSE_CATEGORY FROM defense_dashboard", engine)
    return set(zip(existing["GAME_DATE"], existing["DEFENSE_CATEGORY"]))

def download_date(season, game_date, category):
    # One date's defense dashboard for one category, one row per player
    date = pd.Timestamp(game_date).strftime("%m/%d/%Y")  # the format nba.com uses
    try:
        df = leaguedashptdefend.LeagueDashPtDefend(
            defense_category=category, season=season_name(season), per_mode_simple="Totals",
            date_from_nullable=date, date_to_nullable=date,
        ).get_data_frames()[0]
    except Exception as error:
        print(f"Failed for {game_date}, {category}, the next run retries it: {error}")
        return
    if df.empty:
        print(f"No rows for {game_date}, {category}, the next run retries it")
        return
    df["GAME_DATE"] = game_date
    df["DEFENSE_CATEGORY"] = category
    df.to_sql("defense_dashboard", engine, if_exists="append", index=False)
    print(f"Wrote {len(df)} rows for {game_date}, {category}")

def main():
    done = already_downloaded()
    for day in dates_to_download().itertuples():
        for category in CATEGORIES:
            if (day.GAME_DATE, category) not in done:
                download_date(day.season, day.GAME_DATE, category)
                time.sleep(1)  # pause between requests

main()
