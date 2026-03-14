"""
Flask Routes — All route handlers for the March Madness Dashboard.
"""
import os
import sys
import json
import traceback
import pandas as pd
import numpy as np
from flask import Blueprint, render_template, request, jsonify

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

main_bp = Blueprint('main', __name__)

DATA_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), 'data')
OUTPUT_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), 'outputs')

# Cache loaded data
_cache = {}


def get_data():
    """Load and cache all datasets."""
    if 'loaded' in _cache:
        return _cache

    try:
        _cache['m_teams'] = pd.read_csv(os.path.join(DATA_DIR, 'MTeams.csv'))
        _cache['w_teams'] = pd.read_csv(os.path.join(DATA_DIR, 'WTeams.csv'))
        _cache['m_seeds'] = pd.read_csv(os.path.join(DATA_DIR, 'MNCAATourneySeeds.csv'))
        _cache['w_seeds'] = pd.read_csv(os.path.join(DATA_DIR, 'WNCAATourneySeeds.csv'))
        _cache['m_rs'] = pd.read_csv(os.path.join(DATA_DIR, 'MRegularSeasonCompactResults.csv'))
        _cache['w_rs'] = pd.read_csv(os.path.join(DATA_DIR, 'WRegularSeasonCompactResults.csv'))
        _cache['m_tourney'] = pd.read_csv(os.path.join(DATA_DIR, 'MNCAATourneyCompactResults.csv'))
        _cache['w_tourney'] = pd.read_csv(os.path.join(DATA_DIR, 'WNCAATourneyCompactResults.csv'))
        _cache['m_detailed'] = pd.read_csv(os.path.join(DATA_DIR, 'MRegularSeasonDetailedResults.csv'))
        _cache['conferences'] = pd.read_csv(os.path.join(DATA_DIR, 'Conferences.csv'))
        _cache['m_conf'] = pd.read_csv(os.path.join(DATA_DIR, 'MTeamConferences.csv'))

        # Load metrics if pipeline has been run
        metrics_path = os.path.join(OUTPUT_DIR, 'metrics.json')
        if os.path.exists(metrics_path):
            with open(metrics_path) as f:
                _cache['metrics'] = json.load(f)

        # Load predictions
        s1_path = os.path.join(OUTPUT_DIR, 'submission_stage1.csv')
        s2_path = os.path.join(OUTPUT_DIR, 'submission_stage2.csv')
        if os.path.exists(s1_path):
            _cache['preds_stage1'] = pd.read_csv(s1_path)
        if os.path.exists(s2_path):
            _cache['preds_stage2'] = pd.read_csv(s2_path)

        _cache['loaded'] = True
    except Exception as e:
        _cache['error'] = str(e)
        _cache['loaded'] = True

    return _cache


def get_team_name(team_id, data=None):
    if data is None:
        data = get_data()
    if team_id < 3000:
        teams = data.get('m_teams', pd.DataFrame())
        row = teams[teams['TeamID'] == team_id]
    else:
        teams = data.get('w_teams', pd.DataFrame())
        row = teams[teams['TeamID'] == team_id]
    return row['TeamName'].values[0] if len(row) > 0 else f"Team {team_id}"


@main_bp.route('/')
def index():
    data = get_data()
    m_teams = data.get('m_teams', pd.DataFrame())
    w_teams = data.get('w_teams', pd.DataFrame())
    m_rs = data.get('m_rs', pd.DataFrame())
    w_rs = data.get('w_rs', pd.DataFrame())
    m_tourney = data.get('m_tourney', pd.DataFrame())
    w_tourney = data.get('w_tourney', pd.DataFrame())

    metrics = data.get('metrics', None)
    has_predictions = 'preds_stage1' in data or 'preds_stage2' in data

    stats = {
        'total_teams_m': len(m_teams),
        'total_teams_w': len(w_teams),
        'total_rs_games_m': len(m_rs),
        'total_rs_games_w': len(w_rs),
        'total_tourney_games_m': len(m_tourney),
        'total_tourney_games_w': len(w_tourney),
        'seasons_m': f"{m_rs['Season'].min()}-{m_rs['Season'].max()}" if len(m_rs) > 0 else "N/A",
        'seasons_w': f"{w_rs['Season'].min()}-{w_rs['Season'].max()}" if len(w_rs) > 0 else "N/A",
        'has_predictions': has_predictions,
        'metrics': metrics,
    }

    # Dataset file listing
    csv_files = []
    for f in sorted(os.listdir(DATA_DIR)):
        if f.endswith('.csv'):
            fpath = os.path.join(DATA_DIR, f)
            size_kb = os.path.getsize(fpath) / 1024
            rows = sum(1 for _ in open(fpath, encoding='utf-8')) - 1
            csv_files.append({'name': f, 'size_kb': f"{size_kb:.1f}", 'rows': f"{rows:,}"})

    return render_template('index.html', stats=stats, csv_files=csv_files)


@main_bp.route('/data-understanding')
def data_understanding():
    data = get_data()
    m_rs = data.get('m_rs', pd.DataFrame())
    m_tourney = data.get('m_tourney', pd.DataFrame())
    m_seeds = data.get('m_seeds', pd.DataFrame())
    m_teams = data.get('m_teams', pd.DataFrame())

    # Games per season
    games_per_season = m_rs.groupby('Season').size().reset_index(name='Games')
    season_labels = games_per_season['Season'].tolist()
    season_games = games_per_season['Games'].tolist()

    # Score distribution (last 5 seasons)
    recent = m_rs[m_rs['Season'] >= 2021]
    all_scores = pd.concat([recent['WScore'], recent['LScore']]).tolist()
    score_bins = list(range(30, 130, 5))
    score_hist = np.histogram(all_scores, bins=score_bins)[0].tolist()

    # Seed performance: win % by seed in tournament
    seed_perf = []
    if len(m_seeds) > 0 and len(m_tourney) > 0:
        m_seeds['SeedNum'] = m_seeds['Seed'].apply(lambda x: int(x[1:3]))
        for seed_num in range(1, 17):
            teams = m_seeds[m_seeds['SeedNum'] == seed_num]
            merged = m_tourney.merge(teams[['Season', 'TeamID']], left_on=['Season', 'WTeamID'],
                                     right_on=['Season', 'TeamID'])
            wins = len(merged)
            merged_loss = m_tourney.merge(teams[['Season', 'TeamID']], left_on=['Season', 'LTeamID'],
                                          right_on=['Season', 'TeamID'])
            losses = len(merged_loss)
            total = wins + losses
            win_rate = wins / total if total > 0 else 0
            seed_perf.append({'seed': seed_num, 'win_rate': round(win_rate * 100, 1),
                              'total_games': total, 'wins': wins})

    # Top winning teams all time
    all_wins = m_rs.groupby('WTeamID').size().reset_index(name='Wins')
    all_losses = m_rs.groupby('LTeamID').size().reset_index(name='Losses')
    team_records = all_wins.merge(all_losses, left_on='WTeamID', right_on='LTeamID', how='outer')
    team_records['TeamID'] = team_records['WTeamID'].fillna(team_records['LTeamID']).astype(int)
    team_records['Wins'] = team_records['Wins'].fillna(0).astype(int)
    team_records['Losses'] = team_records['Losses'].fillna(0).astype(int)
    team_records['WinRate'] = team_records['Wins'] / (team_records['Wins'] + team_records['Losses'])
    top_teams = team_records.nlargest(15, 'Wins')
    top_teams_data = []
    for _, row in top_teams.iterrows():
        name = get_team_name(int(row['TeamID']), data)
        top_teams_data.append({
            'name': name, 'wins': int(row['Wins']),
            'losses': int(row['Losses']),
            'win_rate': round(row['WinRate'] * 100, 1)
        })

    # Upset analysis: seed matchups in Round 1
    upsets = []
    if len(m_seeds) > 0 and len(m_tourney) > 0:
        r1 = m_tourney[m_tourney['DayNum'].isin([136, 137])]
        for _, game in r1.iterrows():
            w_seed = m_seeds[(m_seeds['Season'] == game['Season']) & (m_seeds['TeamID'] == game['WTeamID'])]
            l_seed = m_seeds[(m_seeds['Season'] == game['Season']) & (m_seeds['TeamID'] == game['LTeamID'])]
            if len(w_seed) > 0 and len(l_seed) > 0:
                ws = int(w_seed['Seed'].values[0][1:3])
                ls = int(l_seed['Seed'].values[0][1:3])
                if ws > ls:
                    upsets.append({'season': game['Season'], 'winner_seed': ws, 'loser_seed': ls})

    upset_counts = {}
    for u in upsets:
        key = f"{u['winner_seed']} over {u['loser_seed']}"
        upset_counts[key] = upset_counts.get(key, 0) + 1
    top_upsets = sorted(upset_counts.items(), key=lambda x: -x[1])[:10]

    return render_template('data_understanding.html',
                           season_labels=json.dumps(season_labels),
                           season_games=json.dumps(season_games),
                           score_bins=json.dumps([str(b) for b in score_bins[:-1]]),
                           score_hist=json.dumps(score_hist),
                           seed_perf=seed_perf,
                           top_teams=top_teams_data,
                           top_upsets=top_upsets)


@main_bp.route('/features')
def features():
    data = get_data()
    metrics = data.get('metrics', {})

    # Feature importance from XGBoost
    importance = {}
    if metrics and 'mens' in metrics:
        importance = metrics['mens'].get('feature_importance', {})

    # Sort by importance
    sorted_imp = sorted(importance.items(), key=lambda x: -x[1])
    feature_names = [x[0] for x in sorted_imp]
    feature_values = [round(x[1], 4) for x in sorted_imp]

    # Feature descriptions
    feature_desc = {
        'SeedDiff': 'Selisih seed turnamen antara TeamA dan TeamB. Fitur paling prediktif — seed 1 vs 16 hampir selalu menang.',
        'EloDiff': 'Selisih rating Elo. Sistem rating dinamis yang update setiap pertandingan. Tim yang kalahkan lawan kuat mendapat rating lebih tinggi.',
        'OrdinalRankDiff': 'Selisih rata-rata ranking dari Massey Ordinals (KenPom, Sagarin, dll). Ranking pakar yang sudah terbukti akurat.',
        'WinRateDiff': 'Selisih win rate musim reguler. Indikator dasar kekuatan tim.',
        'AvgMarginDiff': 'Selisih rata-rata margin kemenangan. Tim yang menang besar biasanya lebih kuat.',
        'OffEffDiff': 'Selisih offensive efficiency (poin per 100 possessions). Mengukur kemampuan mencetak poin relatif terhadap tempo.',
        'DefEffDiff': 'Selisih defensive efficiency (poin lawan per 100 possessions). Semakin rendah semakin baik.',
        'FGPctDiff': 'Selisih field goal percentage. Akurasi tembakan keseluruhan.',
        'FG3PctDiff': 'Selisih three-point percentage. Tembakan 3 poin semakin penting di basket modern.',
        'FTPctDiff': 'Selisih free throw percentage. Penting di akhir pertandingan ketat.',
        'RebMarginDiff': 'Selisih rebound margin. Tim yang menguasai papan memiliki lebih banyak kesempatan mencetak poin.',
        'AstTORatioDiff': 'Selisih assist-to-turnover ratio. Mengukur efisiensi ball handling dan kebersamaan tim.',
        'TOrateDiff': 'Selisih turnover rate. Tim yang banyak kehilangan bola sulit menang.',
        'TempoDiff': 'Selisih tempo (possessions per game). Menunjukkan gaya bermain (cepat vs lambat).',
        'AvgStlDiff': 'Selisih rata-rata steal. Menunjukkan agresivitas pertahanan.',
        'AvgBlkDiff': 'Selisih rata-rata block. Menunjukkan kemampuan rim protection.',
    }

    return render_template('features.html',
                           feature_names=json.dumps(feature_names),
                           feature_values=json.dumps(feature_values),
                           feature_desc=feature_desc,
                           sorted_importance=sorted_imp)


@main_bp.route('/model')
def model():
    data = get_data()
    metrics = data.get('metrics', {})

    mens = metrics.get('mens', {})
    womens = metrics.get('womens', {})

    model_comparison = {
        'labels': ['Logistic Regression', 'XGBoost', 'Ensemble'],
        'mens_brier': [
            round(mens.get('lr_brier', 0), 4),
            round(mens.get('xgb_brier', 0), 4),
            round(mens.get('ensemble_brier', 0), 4),
        ],
        'womens_brier': [
            round(womens.get('lr_brier', 0), 4),
            round(womens.get('xgb_brier', 0), 4),
            round(womens.get('ensemble_brier', 0), 4),
        ],
        'mens_logloss': [
            round(mens.get('lr_logloss', 0), 4),
            round(mens.get('xgb_logloss', 0), 4),
            round(mens.get('ensemble_logloss', 0), 4),
        ],
    }

    strategy_info = {
        'levels': [
            {
                'name': 'Level 1 — Baseline',
                'strategies': ['Seed Difference', 'Logistic Regression sederhana', 'Elo Rating'],
                'desc': 'Titik awal yang bagus. Seed difference saja sudah memberikan Brier Score ~0.23',
                'status': 'implemented',
            },
            {
                'name': 'Level 2 — Competitive (Digunakan)',
                'strategies': ['XGBoost + Feature Engineering', 'Massey Ordinals Composite', 'Model Ensemble (LR + XGB)'],
                'desc': 'Sweet spot kompetisi. Mayoritas peserta kompetitif di level ini. Target Brier < 0.20',
                'status': 'active',
            },
            {
                'name': 'Level 3 — Advanced',
                'strategies': ['Neural Networks / Embeddings', 'Bayesian Calibration', 'Multi-model Stacking'],
                'desc': 'Top leaderboard. Butuh tuning intensif dan data tambahan.',
                'status': 'future',
            },
        ],
        'evaluation': {
            'metric': 'Brier Score',
            'formula': 'mean((predicted_prob - actual_outcome)²)',
            'perfect': 0.0,
            'random': 0.25,
            'baseline': '~0.23 (seed diff only)',
            'competitive': '< 0.20',
            'top': '< 0.18',
        }
    }

    return render_template('model.html',
                           model_comparison=json.dumps(model_comparison),
                           metrics=metrics,
                           strategy_info=strategy_info)


@main_bp.route('/predictions')
def predictions():
    data = get_data()
    preds1 = data.get('preds_stage1', pd.DataFrame())
    preds2 = data.get('preds_stage2', pd.DataFrame())

    has_predictions = len(preds1) > 0 or len(preds2) > 0

    # Stats about predictions
    pred_stats = {}
    for stage, preds in [('stage1', preds1), ('stage2', preds2)]:
        if len(preds) > 0:
            pred_stats[stage] = {
                'count': len(preds),
                'mean': round(preds['Pred'].mean(), 4),
                'std': round(preds['Pred'].std(), 4),
                'min': round(preds['Pred'].min(), 4),
                'max': round(preds['Pred'].max(), 4),
                'confident_wins': int((preds['Pred'] > 0.8).sum()),
                'confident_losses': int((preds['Pred'] < 0.2).sum()),
                'tossups': int(((preds['Pred'] >= 0.4) & (preds['Pred'] <= 0.6)).sum()),
            }

    # Sample predictions (top most confident)
    sample_preds = []
    target_preds = preds2 if len(preds2) > 0 else preds1
    if len(target_preds) > 0:
        # Most confident that lower-ID wins
        most_confident_win = target_preds.nlargest(10, 'Pred')
        for _, row in most_confident_win.iterrows():
            parts = row['ID'].split('_')
            season = parts[0]
            team_a = int(parts[1])
            team_b = int(parts[2])
            sample_preds.append({
                'id': row['ID'],
                'season': season,
                'team_a': get_team_name(team_a, data),
                'team_b': get_team_name(team_b, data),
                'pred': round(row['Pred'], 4),
                'team_a_id': team_a,
                'team_b_id': team_b,
            })

        # Biggest upsets (closest to 0.5 where lower seed wins)
        most_uncertain = target_preds.iloc[(target_preds['Pred'] - 0.5).abs().argsort()[:10]]
        tossup_preds = []
        for _, row in most_uncertain.iterrows():
            parts = row['ID'].split('_')
            season = parts[0]
            team_a = int(parts[1])
            team_b = int(parts[2])
            tossup_preds.append({
                'id': row['ID'],
                'season': season,
                'team_a': get_team_name(team_a, data),
                'team_b': get_team_name(team_b, data),
                'pred': round(row['Pred'], 4),
            })
    else:
        tossup_preds = []

    # Prediction distribution for chart
    if len(target_preds) > 0:
        bins = np.arange(0, 1.05, 0.05)
        hist_vals = np.histogram(target_preds['Pred'], bins=bins)[0].tolist()
        hist_labels = [f"{bins[i]:.2f}-{bins[i+1]:.2f}" for i in range(len(bins)-1)]
    else:
        hist_vals = []
        hist_labels = []

    return render_template('predictions.html',
                           has_predictions=has_predictions,
                           pred_stats=pred_stats,
                           sample_preds=sample_preds,
                           tossup_preds=tossup_preds,
                           hist_labels=json.dumps(hist_labels),
                           hist_vals=json.dumps(hist_vals))


@main_bp.route('/api/search-matchup')
def search_matchup():
    """API endpoint for searching specific matchup predictions."""
    data = get_data()
    team_name = request.args.get('team', '').strip().lower()
    season = request.args.get('season', '2026')

    target_preds = data.get('preds_stage2', data.get('preds_stage1', pd.DataFrame()))
    if len(target_preds) == 0:
        return jsonify({'results': [], 'error': 'No predictions available. Run the pipeline first.'})

    # Find team ID from name
    m_teams = data.get('m_teams', pd.DataFrame())
    w_teams = data.get('w_teams', pd.DataFrame())
    all_teams = pd.concat([m_teams[['TeamID', 'TeamName']], w_teams[['TeamID', 'TeamName']]])
    matching = all_teams[all_teams['TeamName'].str.lower().str.contains(team_name)]

    if len(matching) == 0:
        return jsonify({'results': [], 'error': f'No team found matching "{team_name}"'})

    team_id = matching['TeamID'].values[0]
    team_real_name = matching['TeamName'].values[0]

    # Find all matchups involving this team
    filtered = target_preds[target_preds['ID'].str.contains(f"_{team_id}_|_{team_id}$")]
    matchups = []
    for _, row in filtered.head(30).iterrows():
        parts = row['ID'].split('_')
        team_a = int(parts[1])
        team_b = int(parts[2])
        opp_id = team_b if team_a == team_id else team_a
        prob_win = row['Pred'] if team_a == team_id else 1 - row['Pred']
        matchups.append({
            'opponent': get_team_name(opp_id, data),
            'prob_win': round(prob_win * 100, 1),
            'matchup_id': row['ID'],
        })

    matchups.sort(key=lambda x: -x['prob_win'])

    return jsonify({'results': matchups, 'team': team_real_name})
