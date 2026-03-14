"""
Data Loader — Load and preprocess all NCAA tournament datasets.
"""
import os
import pandas as pd
import numpy as np

DATA_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), 'data')


def load_csv(filename):
    """Load a CSV from the data directory."""
    return pd.read_csv(os.path.join(DATA_DIR, filename))


def load_teams():
    """Load men's and women's team info."""
    m_teams = load_csv('MTeams.csv')
    w_teams = load_csv('WTeams.csv')
    return m_teams, w_teams


def load_seasons():
    """Load season metadata."""
    m_seasons = load_csv('MSeasons.csv')
    w_seasons = load_csv('WSeasons.csv')
    return m_seasons, w_seasons


def parse_seed(seed_str):
    """Extract numeric seed (1-16) from seed string like 'W01', 'X14a'."""
    return int(seed_str[1:3])


def load_seeds():
    """Load tournament seeds and extract numeric seed values."""
    m_seeds = load_csv('MNCAATourneySeeds.csv')
    w_seeds = load_csv('WNCAATourneySeeds.csv')
    m_seeds['SeedNum'] = m_seeds['Seed'].apply(parse_seed)
    w_seeds['SeedNum'] = w_seeds['Seed'].apply(parse_seed)
    return m_seeds, w_seeds


def load_regular_season_compact():
    """Load regular season compact results."""
    m_rs = load_csv('MRegularSeasonCompactResults.csv')
    w_rs = load_csv('WRegularSeasonCompactResults.csv')
    return m_rs, w_rs


def load_regular_season_detailed():
    """Load regular season detailed results (men 2003+, women 2010+)."""
    m_rsd = load_csv('MRegularSeasonDetailedResults.csv')
    w_rsd = load_csv('WRegularSeasonDetailedResults.csv')
    return m_rsd, w_rsd


def load_tourney_compact():
    """Load NCAA tournament compact results."""
    m_tc = load_csv('MNCAATourneyCompactResults.csv')
    w_tc = load_csv('WNCAATourneyCompactResults.csv')
    return m_tc, w_tc


def load_tourney_detailed():
    """Load NCAA tournament detailed results."""
    m_td = load_csv('MNCAATourneyDetailedResults.csv')
    w_td = load_csv('WNCAATourneyDetailedResults.csv')
    return m_td, w_td


def load_massey_ordinals():
    """Load Massey Ordinals (men only, very large file)."""
    return load_csv('MMasseyOrdinals.csv')


def load_conferences():
    """Load conference data."""
    conferences = load_csv('Conferences.csv')
    m_conf = load_csv('MTeamConferences.csv')
    w_conf = load_csv('WTeamConferences.csv')
    return conferences, m_conf, w_conf


def load_coaches():
    """Load coaching data (men only)."""
    return load_csv('MTeamCoaches.csv')


def load_sample_submissions():
    """Load sample submission files to know required matchup IDs."""
    stage1 = load_csv('SampleSubmissionStage1.csv')
    stage2 = load_csv('SampleSubmissionStage2.csv')
    return stage1, stage2


def get_all_regular_season_games(compact_df):
    """
    Convert compact results into a symmetric format where each game
    produces two rows: one from winner's perspective, one from loser's.
    Returns DataFrame with columns: Season, TeamID, OppID, Score, OppScore, Win, Loc
    """
    winners = compact_df[['Season', 'DayNum', 'WTeamID', 'WScore', 'LTeamID', 'LScore', 'WLoc']].copy()
    winners.columns = ['Season', 'DayNum', 'TeamID', 'Score', 'OppID', 'OppScore', 'Loc']
    winners['Win'] = 1

    losers = compact_df[['Season', 'DayNum', 'LTeamID', 'LScore', 'WTeamID', 'WScore', 'WLoc']].copy()
    losers.columns = ['Season', 'DayNum', 'TeamID', 'Score', 'OppID', 'OppScore', 'Loc']
    # Flip location for losers
    losers['Loc'] = losers['Loc'].map({'H': 'A', 'A': 'H', 'N': 'N'})
    losers['Win'] = 0

    all_games = pd.concat([winners, losers], ignore_index=True)
    all_games.sort_values(['Season', 'DayNum'], inplace=True)
    return all_games


def build_season_stats(compact_df):
    """
    Build season-level team statistics from compact results.
    Returns DataFrame: Season, TeamID, Wins, Losses, WinRate, AvgScore, AvgOppScore, AvgMargin
    """
    games = get_all_regular_season_games(compact_df)

    stats = games.groupby(['Season', 'TeamID']).agg(
        Wins=('Win', 'sum'),
        Games=('Win', 'count'),
        AvgScore=('Score', 'mean'),
        AvgOppScore=('OppScore', 'mean'),
    ).reset_index()

    stats['Losses'] = stats['Games'] - stats['Wins']
    stats['WinRate'] = stats['Wins'] / stats['Games']
    stats['AvgMargin'] = stats['AvgScore'] - stats['AvgOppScore']

    return stats


def build_detailed_stats(detailed_df):
    """
    Build advanced stats from detailed results.
    Computes shooting %, rebounding, assist/TO ratio, etc. for each team per season.
    """
    # Winner stats
    w_stats = detailed_df.copy()
    w_stats['TeamID'] = w_stats['WTeamID']
    w_stats['FGM'] = w_stats['WFGM']
    w_stats['FGA'] = w_stats['WFGA']
    w_stats['FGM3'] = w_stats['WFGM3']
    w_stats['FGA3'] = w_stats['WFGA3']
    w_stats['FTM'] = w_stats['WFTM']
    w_stats['FTA'] = w_stats['WFTA']
    w_stats['OR'] = w_stats['WOR']
    w_stats['DR'] = w_stats['WDR']
    w_stats['Ast'] = w_stats['WAst']
    w_stats['TO'] = w_stats['WTO']
    w_stats['Stl'] = w_stats['WStl']
    w_stats['Blk'] = w_stats['WBlk']
    w_stats['PF'] = w_stats['WPF']
    # Opponent stats from losing team
    w_stats['OppFGM'] = w_stats['LFGM']
    w_stats['OppFGA'] = w_stats['LFGA']
    w_stats['OppOR'] = w_stats['LOR']
    w_stats['OppDR'] = w_stats['LDR']
    w_stats['OppTO'] = w_stats['LTO']
    w_stats['Score'] = w_stats['WScore']
    w_stats['OppScore'] = w_stats['LScore']

    # Loser stats
    l_stats = detailed_df.copy()
    l_stats['TeamID'] = l_stats['LTeamID']
    l_stats['FGM'] = l_stats['LFGM']
    l_stats['FGA'] = l_stats['LFGA']
    l_stats['FGM3'] = l_stats['LFGM3']
    l_stats['FGA3'] = l_stats['LFGA3']
    l_stats['FTM'] = l_stats['LFTM']
    l_stats['FTA'] = l_stats['LFTA']
    l_stats['OR'] = l_stats['LOR']
    l_stats['DR'] = l_stats['LDR']
    l_stats['Ast'] = l_stats['LAst']
    l_stats['TO'] = l_stats['LTO']
    l_stats['Stl'] = l_stats['LStl']
    l_stats['Blk'] = l_stats['LBlk']
    l_stats['PF'] = l_stats['LPF']
    l_stats['OppFGM'] = l_stats['WFGM']
    l_stats['OppFGA'] = l_stats['WFGA']
    l_stats['OppOR'] = l_stats['WOR']
    l_stats['OppDR'] = l_stats['WDR']
    l_stats['OppTO'] = l_stats['WTO']
    l_stats['Score'] = l_stats['LScore']
    l_stats['OppScore'] = l_stats['WScore']

    cols = ['Season', 'TeamID', 'FGM', 'FGA', 'FGM3', 'FGA3', 'FTM', 'FTA',
            'OR', 'DR', 'Ast', 'TO', 'Stl', 'Blk', 'PF',
            'OppFGM', 'OppFGA', 'OppOR', 'OppDR', 'OppTO', 'Score', 'OppScore']

    all_games = pd.concat([w_stats[cols], l_stats[cols]], ignore_index=True)

    agg = all_games.groupby(['Season', 'TeamID']).agg(
        FGPct=('FGM', lambda x: x.sum() / all_games.loc[x.index, 'FGA'].sum() if all_games.loc[x.index, 'FGA'].sum() > 0 else 0),
        FG3Pct=('FGM3', lambda x: x.sum() / all_games.loc[x.index, 'FGA3'].sum() if all_games.loc[x.index, 'FGA3'].sum() > 0 else 0),
        FTPct=('FTM', lambda x: x.sum() / all_games.loc[x.index, 'FTA'].sum() if all_games.loc[x.index, 'FTA'].sum() > 0 else 0),
        AvgOR=('OR', 'mean'),
        AvgDR=('DR', 'mean'),
        AvgAst=('Ast', 'mean'),
        AvgTO=('TO', 'mean'),
        AvgStl=('Stl', 'mean'),
        AvgBlk=('Blk', 'mean'),
        AvgPF=('PF', 'mean'),
        OppFGPct=('OppFGM', lambda x: x.sum() / all_games.loc[x.index, 'OppFGA'].sum() if all_games.loc[x.index, 'OppFGA'].sum() > 0 else 0),
    ).reset_index()

    # Simpler aggregation for shooting percentages
    simple_agg = all_games.groupby(['Season', 'TeamID']).agg(
        TotalFGM=('FGM', 'sum'), TotalFGA=('FGA', 'sum'),
        TotalFGM3=('FGM3', 'sum'), TotalFGA3=('FGA3', 'sum'),
        TotalFTM=('FTM', 'sum'), TotalFTA=('FTA', 'sum'),
        TotalOR=('OR', 'sum'), TotalDR=('DR', 'sum'),
        TotalAst=('Ast', 'sum'), TotalTO=('TO', 'sum'),
        TotalStl=('Stl', 'sum'), TotalBlk=('Blk', 'sum'),
        TotalOppFGM=('OppFGM', 'sum'), TotalOppFGA=('OppFGA', 'sum'),
        TotalOppOR=('OppOR', 'sum'), TotalOppDR=('OppDR', 'sum'),
        TotalOppTO=('OppTO', 'sum'),
        TotalScore=('Score', 'sum'), TotalOppScore=('OppScore', 'sum'),
        GameCount=('Score', 'count'),
    ).reset_index()

    simple_agg['FGPct'] = simple_agg['TotalFGM'] / simple_agg['TotalFGA'].replace(0, 1)
    simple_agg['FG3Pct'] = simple_agg['TotalFGM3'] / simple_agg['TotalFGA3'].replace(0, 1)
    simple_agg['FTPct'] = simple_agg['TotalFTM'] / simple_agg['TotalFTA'].replace(0, 1)
    simple_agg['FTRate'] = simple_agg['TotalFTA'] / simple_agg['TotalFGA'].replace(0, 1)
    simple_agg['AvgOR'] = simple_agg['TotalOR'] / simple_agg['GameCount']
    simple_agg['AvgDR'] = simple_agg['TotalDR'] / simple_agg['GameCount']
    simple_agg['RebMargin'] = (simple_agg['TotalOR'] + simple_agg['TotalDR'] -
                                simple_agg['TotalOppOR'] - simple_agg['TotalOppDR']) / simple_agg['GameCount']
    simple_agg['AstTORatio'] = simple_agg['TotalAst'] / simple_agg['TotalTO'].replace(0, 1)
    simple_agg['AvgStl'] = simple_agg['TotalStl'] / simple_agg['GameCount']
    simple_agg['AvgBlk'] = simple_agg['TotalBlk'] / simple_agg['GameCount']
    simple_agg['OppFGPct'] = simple_agg['TotalOppFGM'] / simple_agg['TotalOppFGA'].replace(0, 1)
    simple_agg['TORate'] = simple_agg['TotalTO'] / simple_agg['GameCount']

    # Possessions estimate: FGA - OR + TO + 0.475*FTA
    simple_agg['Poss'] = (simple_agg['TotalFGA'] - simple_agg['TotalOR'] +
                          simple_agg['TotalTO'] + 0.475 * simple_agg['TotalFTA']) / simple_agg['GameCount']
    simple_agg['OffEff'] = simple_agg['TotalScore'] / (simple_agg['Poss'] * simple_agg['GameCount']).replace(0, 1) * 100
    simple_agg['DefEff'] = simple_agg['TotalOppScore'] / (simple_agg['Poss'] * simple_agg['GameCount']).replace(0, 1) * 100
    simple_agg['Tempo'] = simple_agg['Poss']

    result_cols = ['Season', 'TeamID', 'FGPct', 'FG3Pct', 'FTPct', 'FTRate',
                   'AvgOR', 'AvgDR', 'RebMargin', 'AstTORatio', 'AvgStl', 'AvgBlk',
                   'OppFGPct', 'TORate', 'OffEff', 'DefEff', 'Tempo']

    return simple_agg[result_cols]
