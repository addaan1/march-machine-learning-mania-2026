"""
Feature Engineering — Elo ratings, Massey Ordinals processing, matchup features.
Optimized with vectorized operations for large-scale prediction generation.
"""
import numpy as np
import pandas as pd


def build_elo_ratings(compact_results_df, k_factor=32, home_advantage=100,
                      mean_reversion=0.75, initial_elo=1500):
    """
    Build Elo ratings from game results chronologically.
    Returns dict: {(season, team_id): final_elo_for_that_season}
    """
    elo = {}
    season_elos = {}

    df = compact_results_df.sort_values(['Season', 'DayNum']).reset_index(drop=True)
    current_season = None

    for _, row in df.iterrows():
        season = row['Season']
        w_team = row['WTeamID']
        l_team = row['LTeamID']
        w_loc = row.get('WLoc', 'N')

        if season != current_season:
            if current_season is not None:
                for tid in elo:
                    season_elos[(current_season, tid)] = elo[tid]
                for tid in elo:
                    elo[tid] = mean_reversion * elo[tid] + (1 - mean_reversion) * initial_elo
            current_season = season

        if w_team not in elo:
            elo[w_team] = initial_elo
        if l_team not in elo:
            elo[l_team] = initial_elo

        w_elo = elo[w_team]
        l_elo = elo[l_team]

        if w_loc == 'H':
            w_elo_adj = w_elo + home_advantage
            l_elo_adj = l_elo
        elif w_loc == 'A':
            w_elo_adj = w_elo
            l_elo_adj = l_elo + home_advantage
        else:
            w_elo_adj = w_elo
            l_elo_adj = l_elo

        w_expected = 1.0 / (1.0 + 10.0 ** ((l_elo_adj - w_elo_adj) / 400.0))
        l_expected = 1.0 - w_expected

        elo[w_team] = w_elo + k_factor * (1 - w_expected)
        elo[l_team] = l_elo + k_factor * (0 - l_expected)

    for tid in elo:
        season_elos[(current_season, tid)] = elo[tid]

    return season_elos


def elo_dict_to_df(season_elos):
    """Convert elo dict to DataFrame."""
    records = [{'Season': s, 'TeamID': t, 'Elo': e} for (s, t), e in season_elos.items()]
    return pd.DataFrame(records)


def process_massey_ordinals(massey_df, systems=None):
    """
    Process Massey Ordinals to get end-of-season composite rankings.
    """
    if systems is None:
        systems = ['POM', 'SAG', 'MOR', 'DOL', 'COL', 'WOL', 'RPI', 'AP', 'USA']

    final_ranks = massey_df[massey_df['RankingDayNum'] == 133].copy()
    if len(final_ranks) == 0:
        max_day = massey_df['RankingDayNum'].max()
        final_ranks = massey_df[massey_df['RankingDayNum'] >= max_day - 5].copy()

    available_systems = final_ranks['SystemName'].unique()
    used_systems = [s for s in systems if s in available_systems]
    if len(used_systems) == 0:
        used_systems = list(available_systems)[:10]

    filtered = final_ranks[final_ranks['SystemName'].isin(used_systems)]
    composite = filtered.groupby(['Season', 'TeamID']).agg(
        AvgOrdinalRank=('OrdinalRank', 'mean'),
        NumSystems=('SystemName', 'count'),
        BestRank=('OrdinalRank', 'min'),
        WorstRank=('OrdinalRank', 'max'),
    ).reset_index()

    return composite


def _build_team_features_table(season_stats, detailed_stats, elo_df, massey_df, seeds_df):
    """
    Build a unified team features table: one row per (Season, TeamID) with all features.
    This is the key to vectorized matchup construction.
    """
    # Start with season stats
    features = season_stats[['Season', 'TeamID', 'WinRate', 'AvgScore', 'AvgOppScore', 'AvgMargin']].copy()

    # Merge detailed stats
    detail_cols = ['Season', 'TeamID', 'FGPct', 'FG3Pct', 'FTPct', 'FTRate',
                   'RebMargin', 'AstTORatio', 'AvgStl', 'AvgBlk', 'OppFGPct',
                   'TORate', 'OffEff', 'DefEff', 'Tempo']
    if len(detailed_stats) > 0:
        features = features.merge(detailed_stats[detail_cols], on=['Season', 'TeamID'], how='left')

    # Merge Elo
    features = features.merge(elo_df[['Season', 'TeamID', 'Elo']], on=['Season', 'TeamID'], how='left')
    features['Elo'] = features['Elo'].fillna(1500)

    # Merge Seeds
    if 'SeedNum' in seeds_df.columns:
        features = features.merge(seeds_df[['Season', 'TeamID', 'SeedNum']], on=['Season', 'TeamID'], how='left')
        features['SeedNum'] = features['SeedNum'].fillna(8)
    else:
        features['SeedNum'] = 8

    # Merge Massey Ordinals
    if massey_df is not None and len(massey_df) > 0:
        features = features.merge(massey_df[['Season', 'TeamID', 'AvgOrdinalRank']],
                                  on=['Season', 'TeamID'], how='left')
        features['AvgOrdinalRank'] = features['AvgOrdinalRank'].fillna(175)
    else:
        features['AvgOrdinalRank'] = 175

    # Fill NaN with sensible defaults
    fill_defaults = {
        'WinRate': 0.5, 'AvgScore': 70, 'AvgOppScore': 70, 'AvgMargin': 0,
        'FGPct': 0.44, 'FG3Pct': 0.33, 'FTPct': 0.70, 'FTRate': 0.30,
        'RebMargin': 0, 'AstTORatio': 1.0, 'AvgStl': 7, 'AvgBlk': 3,
        'OppFGPct': 0.44, 'TORate': 13, 'OffEff': 100, 'DefEff': 100, 'Tempo': 68,
    }
    features = features.fillna(fill_defaults)

    return features


# Columns that will become diff features
_DIFF_COLS = ['SeedNum', 'WinRate', 'AvgScore', 'AvgOppScore', 'AvgMargin',
              'FGPct', 'FG3Pct', 'FTPct', 'FTRate', 'RebMargin', 'AstTORatio',
              'AvgStl', 'AvgBlk', 'OppFGPct', 'TORate', 'OffEff', 'DefEff',
              'Tempo', 'Elo', 'AvgOrdinalRank']

_FEATURE_NAMES = [c + 'Diff' for c in _DIFF_COLS]


def _build_matchup_diffs_vectorized(matchups_df, team_features):
    """
    Build matchup features (TeamA - TeamB) using vectorized merges.
    matchups_df must have columns: Season, TeamA, TeamB
    Returns: DataFrame of feature diffs aligned with matchups_df index
    """
    # Merge TeamA features
    merged_a = matchups_df.merge(
        team_features, left_on=['Season', 'TeamA'], right_on=['Season', 'TeamID'], how='left'
    )

    # Merge TeamB features
    merged_b = matchups_df.merge(
        team_features, left_on=['Season', 'TeamB'], right_on=['Season', 'TeamID'], how='left'
    )

    # Compute diffs for all columns at once
    diff_data = {}
    for col in _DIFF_COLS:
        col_a = merged_a[col].fillna(0).values if col in merged_a.columns else np.zeros(len(matchups_df))
        col_b = merged_b[col].fillna(0).values if col in merged_b.columns else np.zeros(len(matchups_df))
        diff_data[col + 'Diff'] = col_a - col_b

    return pd.DataFrame(diff_data, index=matchups_df.index)


def build_training_data(tourney_compact_df, season_stats, detailed_stats,
                        elo_df, massey_df, seeds_df, min_season=2003):
    """
    Build training dataset from historical tournament results (vectorized).
    """
    df = tourney_compact_df[tourney_compact_df['Season'] >= min_season].copy()

    # Build team features table
    team_features = _build_team_features_table(
        season_stats, detailed_stats, elo_df, massey_df, seeds_df
    )

    # Create matchup rows: lower TeamID = TeamA
    df['TeamA'] = df[['WTeamID', 'LTeamID']].min(axis=1)
    df['TeamB'] = df[['WTeamID', 'LTeamID']].max(axis=1)
    df['Target'] = (df['WTeamID'] == df['TeamA']).astype(int)

    # Build diffs vectorized
    X = _build_matchup_diffs_vectorized(df[['Season', 'TeamA', 'TeamB']], team_features)
    y = df['Target'].values

    return X, y


def build_prediction_features(submission_df, season_stats, detailed_stats,
                               elo_df, massey_df, seeds_df):
    """
    Build feature matrix for submission matchups (vectorized — handles 500K+ rows fast).
    """
    # Parse submission IDs
    parts = submission_df['ID'].str.split('_', expand=True)
    matchups = pd.DataFrame({
        'Season': parts[0].astype(int),
        'TeamA': parts[1].astype(int),
        'TeamB': parts[2].astype(int),
    }, index=submission_df.index)

    # Build team features table
    team_features = _build_team_features_table(
        season_stats, detailed_stats, elo_df, massey_df, seeds_df
    )

    # Build diffs vectorized
    X = _build_matchup_diffs_vectorized(matchups, team_features)
    ids = submission_df['ID'].tolist()

    return X, ids
