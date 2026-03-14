"""
Run Pipeline — Full end-to-end March Madness prediction pipeline.
Loads data, engineers features, trains models, and generates submissions.
"""
import os
import sys
import time
import json
import warnings
import numpy as np
import pandas as pd

warnings.filterwarnings('ignore')

# Add project root to path
sys.path.insert(0, os.path.dirname(__file__))

from pipeline.data_loader import (
    load_regular_season_compact, load_regular_season_detailed,
    load_tourney_compact, load_seeds, load_massey_ordinals,
    load_sample_submissions, build_season_stats, build_detailed_stats,
    load_teams
)
from pipeline.feature_engineering import (
    build_elo_ratings, elo_dict_to_df, process_massey_ordinals,
    build_training_data, build_prediction_features
)
from pipeline.model import MarchMadnessModel

OUTPUT_DIR = os.path.join(os.path.dirname(__file__), 'outputs')
os.makedirs(OUTPUT_DIR, exist_ok=True)


def run_pipeline(gender='M', verbose=True):
    """
    Run the full pipeline for men's or women's data.
    gender: 'M' for men, 'W' for women
    """
    prefix = "Men's" if gender == 'M' else "Women's"

    if verbose:
        print(f"\n{'='*60}")
        print(f"  {prefix} NCAA Tournament Prediction Pipeline")
        print(f"{'='*60}")

    # 1. Load data
    if verbose:
        print(f"\n[1/6] Loading {prefix} data...")
    t0 = time.time()

    m_rs_compact, w_rs_compact = load_regular_season_compact()
    m_rs_detailed, w_rs_detailed = load_regular_season_detailed()
    m_tourney, w_tourney = load_tourney_compact()
    m_seeds, w_seeds = load_seeds()

    rs_compact = m_rs_compact if gender == 'M' else w_rs_compact
    rs_detailed = m_rs_detailed if gender == 'M' else w_rs_detailed
    tourney = m_tourney if gender == 'M' else w_tourney
    seeds = m_seeds if gender == 'M' else w_seeds

    if verbose:
        print(f"  Regular season games: {len(rs_compact):,}")
        print(f"  Detailed games: {len(rs_detailed):,}")
        print(f"  Tournament games: {len(tourney):,}")
        print(f"  Time: {time.time()-t0:.1f}s")

    # 2. Build season stats
    if verbose:
        print(f"\n[2/6] Building season stats...")
    t0 = time.time()

    season_stats = build_season_stats(rs_compact)
    detailed_stats = build_detailed_stats(rs_detailed)

    if verbose:
        print(f"  Season stats: {len(season_stats):,} team-seasons")
        print(f"  Detailed stats: {len(detailed_stats):,} team-seasons")
        print(f"  Time: {time.time()-t0:.1f}s")

    # 3. Build Elo ratings
    if verbose:
        print(f"\n[3/6] Computing Elo ratings...")
    t0 = time.time()

    elo_dict = build_elo_ratings(rs_compact)
    elo_df = elo_dict_to_df(elo_dict)

    if verbose:
        print(f"  Elo ratings: {len(elo_df):,} team-seasons")
        print(f"  Time: {time.time()-t0:.1f}s")

    # 4. Process Massey Ordinals (men only)
    massey_composite = None
    if gender == 'M':
        if verbose:
            print(f"\n[4/6] Processing Massey Ordinals...")
        t0 = time.time()

        massey = load_massey_ordinals()
        massey_composite = process_massey_ordinals(massey)

        if verbose:
            print(f"  Raw ordinals: {len(massey):,} records")
            print(f"  Composite rankings: {len(massey_composite):,} team-seasons")
            print(f"  Time: {time.time()-t0:.1f}s")
    else:
        if verbose:
            print(f"\n[4/6] Skipping Massey Ordinals (women's data)")

    # 5. Build training data & train model
    if verbose:
        print(f"\n[5/6] Training model...")
    t0 = time.time()

    min_season = 2003 if gender == 'M' else 2010
    X_train, y_train = build_training_data(
        tourney, season_stats, detailed_stats, elo_df, massey_composite, seeds,
        min_season=min_season
    )

    if verbose:
        print(f"  Training samples: {len(X_train)}")
        print(f"  Features: {len(X_train.columns)}")

    model = MarchMadnessModel(use_xgboost=True)
    metrics = model.train(X_train, y_train)

    if verbose:
        print(f"\n  --- Cross-Validation Metrics ---")
        print(f"  LR  Brier Score:       {metrics['lr_brier']:.4f}")
        print(f"  XGB (Uncal) Brier:     {metrics['xgb_uncal_brier']:.4f}")
        print(f"  XGB (Calibrated) Brier:{metrics['xgb_brier']:.4f}")
        print(f"  Ensemble Brier Score:  {metrics['ensemble_brier']:.4f}")
        print(f"  LR Weight:             {metrics['lr_weight']:.2%}")
        print(f"  XGB Weight:            {metrics['xgb_weight']:.2%}")
        
        # Print Top 5 Features
        if 'feature_importance' in metrics:
            print(f"\n  --- Top 5 Features (XGBoost) ---")
            sorted_feats = sorted(metrics['feature_importance'].items(), key=lambda x: x[1], reverse=True)
            for i, (feat, imp) in enumerate(sorted_feats[:5]):
                print(f"  {i+1}. {feat:<20} : {imp:.4f}")
        
        print(f"  Time: {time.time()-t0:.1f}s")

    # 6. Generate submissions
    if verbose:
        print(f"\n[6/6] Generating predictions...")
    t0 = time.time()

    stage1, stage2 = load_sample_submissions()

    # Filter to appropriate gender based on TeamID range
    # Men: 1000-1999, Women: 3000-3999
    if gender == 'M':
        stage1 = stage1[stage1['ID'].apply(lambda x: int(x.split('_')[1]) < 3000)]
        stage2 = stage2[stage2['ID'].apply(lambda x: int(x.split('_')[1]) < 3000)]
    else:
        stage1 = stage1[stage1['ID'].apply(lambda x: int(x.split('_')[1]) >= 3000)]
        stage2 = stage2[stage2['ID'].apply(lambda x: int(x.split('_')[1]) >= 3000)]

    results = {}

    for stage_name, stage_df in [('stage1', stage1), ('stage2', stage2)]:
        if len(stage_df) == 0:
            continue

        X_pred, ids = build_prediction_features(
            stage_df, season_stats, detailed_stats, elo_df, massey_composite, seeds
        )
        probs = model.predict(X_pred)

        results[stage_name] = pd.DataFrame({'ID': ids, 'Pred': probs})

        if verbose:
            print(f"  {stage_name}: {len(probs):,} predictions")

    if verbose:
        print(f"  Time: {time.time()-t0:.1f}s")

    return {
        'model': model,
        'metrics': metrics,
        'season_stats': season_stats,
        'detailed_stats': detailed_stats,
        'elo_df': elo_df,
        'massey_composite': massey_composite,
        'seeds': seeds,
        'X_train': X_train,
        'y_train': y_train,
        'predictions': results,
        'gender': gender,
    }


def main():
    print("=" * 60)
    print("  March Machine Learning Mania 2026")
    print("  NCAA Tournament Prediction Pipeline")
    print("=" * 60)

    # Run Men's pipeline
    men_results = run_pipeline('M')

    # Run Women's pipeline
    women_results = run_pipeline('W')

    # Combine submissions
    all_stage1 = []
    all_stage2 = []

    for results in [men_results, women_results]:
        preds = results['predictions']
        if 'stage1' in preds:
            all_stage1.append(preds['stage1'])
        if 'stage2' in preds:
            all_stage2.append(preds['stage2'])

    if all_stage1:
        stage1_combined = pd.concat(all_stage1, ignore_index=True)
        stage1_combined.to_csv(os.path.join(OUTPUT_DIR, 'submission_stage1.csv'), index=False)
        print(f"\n✓ Stage 1 submission: {len(stage1_combined):,} rows → outputs/submission_stage1.csv")

    if all_stage2:
        stage2_combined = pd.concat(all_stage2, ignore_index=True)
        stage2_combined.to_csv(os.path.join(OUTPUT_DIR, 'submission_stage2.csv'), index=False)
        print(f"✓ Stage 2 submission: {len(stage2_combined):,} rows → outputs/submission_stage2.csv")

    # Save metrics for the Flask app
    combined_metrics = {
        'mens': men_results['metrics'],
        'womens': women_results['metrics'],
    }
    # Remove non-serializable objects
    for k in combined_metrics:
        combined_metrics[k] = {
            key: val for key, val in combined_metrics[k].items()
            if isinstance(val, (int, float, str, dict, list))
        }

    with open(os.path.join(OUTPUT_DIR, 'metrics.json'), 'w') as f:
        json.dump(combined_metrics, f, indent=2)

    print(f"\n{'='*60}")
    print(f"  Pipeline Complete!")
    print(f"{'='*60}")

    return men_results, women_results


if __name__ == '__main__':
    main()
