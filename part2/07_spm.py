from urllib.parse import quote
import numpy as np
import pandas as pd
from sklearn.linear_model import RidgeCV
from sqlalchemy import create_engine

engine = create_engine("mysql+pymysql://nba:" + quote("change-this-password") + "@localhost/nba")

# Statistical Plus-Minus (SPM), date by date. On every date, two regressions of the players' career RAPM
# on their career box score rates, both as of that date: one for offense, one for defense.
# That date's coefficients then turn the time-decayed rates of the players who played that date
# into their SPM ratings for that date (spm_by_date). A player's latest row is his current rating.
# The same coefficients applied to the career rates give in-sample SPM (spm_in_sample): what the regression
# fitted, for every regression player and date, comparable to RAPM as of that date.
# Inputs: rapm_daily (01_rapm.py with DAILY = True), career_rates_by_date (05_career_rates.py),
# rates_by_date (06_predict_next_game.py).
# drapm counts points allowed, so lower is better, and the same goes for dspm. Total SPM is ospm - dspm.

# The box score stats, each per possession as in 05 and 06
STATS = [
    "FG2_MADE", "FG2_MISSED", "FG3_MADE", "FG3_MISSED", "FT_MADE", "FT_MISSED",
    "OREB", "AST", "TOV", "DREB", "STL", "BLK", "PF",
]

# Candidate penalties for the Ridge; RidgeCV picks one per regression and date
LAMBDAS = np.array([2.0 ** i for i in range(-10, 16)])

# ----- Loading the data -----

def load_table(name):
    table = pd.read_sql(f"SELECT * FROM {name}", engine).astype({"player_id": int})
    return table.sort_values("game_date", kind="stable").reset_index(drop=True)

def latest_rows(table, date):
    # Each player's latest row on or before this date
    return table[table["game_date"] <= date].groupby("player_id").tail(1)

# ----- The regression -----

def z_scores(rates, mean, sd):
    # Each stat measured in standard deviations from the mean of that date's regression players
    return (rates[STATS] - mean) / sd

def fit_spm(players, mean, sd, rapm, standard_error):
    # Ridge of his career RAPM on his z-scored career rates. Each player is weighted by 1 / SE²:
    # the more precisely his RAPM is known, the more he counts.
    # Even a player who barely played has a small SE, because the RAPM penalty alone makes his
    # rating "known" to be near 0. So we subtract the smallest weight: the player with the
    # largest SE gets weight 0. The weights are then scaled to average 1.
    weight = 1 / players[standard_error] ** 2
    weight = weight - weight.min()
    weight = weight / weight.mean()
    model = RidgeCV(alphas=LAMBDAS)
    model.fit(z_scores(players, mean, sd), players[rapm], sample_weight=weight)
    return model

def coefficient_rows(date, offense, defense):
    # One row per regression: the chosen lambda, the intercept and one coefficient per stat
    rows = []
    for side, model in [("offense", offense), ("defense", defense)]:
        row = {"game_date": date, "side": side, "lambda": model.alpha_, "intercept": model.intercept_}
        row.update(dict(zip(STATS, model.coef_)))
        rows.append(row)
    return rows

def spm_for_date(date, rapm, career, current):
    # The regression players: everyone with a RAPM as of this date, with his career rates as of this date
    players = rapm[rapm["game_date"] == date].merge(latest_rows(career, date)[["player_id"] + STATS], on="player_id")
    mean = players[STATS].mean()
    sd = players[STATS].std().replace(0, 1)  # a stat on which all players are still equal stays at 0
    offense = fit_spm(players, mean, sd, "orapm", "orapm_se")
    defense = fit_spm(players, mean, sd, "drapm", "drapm_se")

    # In-sample: the coefficients applied to the regression players' own career rates
    in_sample = spm_from_rates(players, mean, sd, offense, defense)
    # Ratings for the players who played on this date, from their time-decayed rates after this date
    played = current[current["game_date"] == date]
    ratings = spm_from_rates(played, mean, sd, offense, defense)
    return ratings, in_sample, coefficient_rows(date, offense, defense)

def spm_from_rates(rates, mean, sd, offense, defense):
    # The coefficients applied to rates z-scored like the regression players': one row per player
    ratings = rates[["game_date", "player_id"]].copy()
    if rates.empty:
        return ratings  # no box scores for this date
    z = z_scores(rates, mean, sd)
    ratings["ospm"] = offense.predict(z)
    ratings["dspm"] = defense.predict(z)  # defensive SPM: points allowed, lower is better
    ratings["spm"] = ratings["ospm"] - ratings["dspm"]
    return ratings

def print_coefficients(coefficients):
    # How much RAPM (per 100 possessions) changes for one standard deviation more of each stat, on the latest date
    latest = coefficients[coefficients["game_date"] == coefficients["game_date"].max()].set_index("side")
    table = (latest[STATS + ["intercept"]] * 100).T
    print(f"\nCoefficients on {latest['game_date'].iloc[0]}, per 100 possessions, per standard deviation of each stat")
    print(table.round(2).to_string())
    print(f"Lambda: offense {latest.loc['offense', 'lambda']}, defense {latest.loc['defense', 'lambda']}")

# ----- Run -----

def main():
    rapm = load_table("rapm_daily")
    career = load_table("career_rates_by_date")
    current = load_table("rates_by_date")

    all_ratings, all_in_sample, all_coefficients = [], [], []
    for date in sorted(rapm["game_date"].unique()):
        ratings, in_sample, coefficients = spm_for_date(date, rapm, career, current)
        all_ratings.append(ratings)
        all_in_sample.append(in_sample)
        all_coefficients.extend(coefficients)
        print(f"{date}: {len(ratings)} players")

    ratings = pd.concat(all_ratings, ignore_index=True)
    in_sample = pd.concat(all_in_sample, ignore_index=True)
    coefficients = pd.DataFrame(all_coefficients)
    ratings.to_sql("spm_by_date", engine, if_exists="replace", index=False)
    in_sample.to_sql("spm_in_sample", engine, if_exists="replace", index=False)
    coefficients.to_sql("spm_coefficients", engine, if_exists="replace", index=False)
    print(f"\nWrote {len(ratings)} player games to spm_by_date, {len(in_sample)} rows to spm_in_sample "
          f"and {len(coefficients)} rows to spm_coefficients")

    print_coefficients(coefficients)
    print("\nTop 10, current ratings")
    current_ratings = ratings.groupby("player_id").tail(1)
    print(current_ratings.sort_values("spm", ascending=False).head(10).round(2).to_string(index=False))

main()
