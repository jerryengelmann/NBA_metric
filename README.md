# How to build an NBA player metric

Code for the article series by Jeremias Engelmann. The articles are on [roycewebb.com](https://roycewebb.com).

- [Part 1](ADD-LINK-HERE): downloading the data, building lineup data from the play-by-play, running RAPM and testing it out of sample

## What you need

- Python and a MySQL database
- These Python packages:

```
pip install nba_api pandas numpy scipy sqlalchemy pymysql
```

## Running the scripts

Run them in this order. Each download script only requests what isn't in your database yet, so you can rerun them every day to add new games.

| Script | Reads | Writes |
|---|---|---|
| `01_game_log.py` | NBA API | `team_game_log`: game IDs and dates |
| `02_play_by_play.py` | `team_game_log`, NBA API | `play_by_play` |
| `03_game_rotation.py` | `team_game_log`, NBA API | `game_rotation`: each player's check-in and check-out times |
| `04_player_info.py` | `game_rotation`, NBA API | `player_info`: names and other details |
| `05_lineups.py` | `play_by_play`, `game_rotation` | `lineups`: one row per possession, with the 10 players on the floor |
| `06_rapm.py` | `lineups`, `team_game_log` | `rapm`, or `rapm_daily` and `rapm_daily_baseline` |
| `07_out_of_sample.py` | `lineups`, `team_game_log`, `rapm_daily`, `rapm_daily_baseline` | prints the prediction errors |

## Options

- **Season:** `01_game_log.py` downloads the season set in its `LeagueGameLog` line.
- **Daily RAPM:** set `DAILY = True` and `SEASON` at the top of `06_rapm.py` to get one set of ratings per date of that season, each using only the games up to that date. `07_out_of_sample.py` needs these.
- **Lambdas:** `06_rapm.py` picks the offensive and defensive lambdas by cross-validation from the values in `LAMBDAS`.
