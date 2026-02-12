
import pandas as pd
import numpy as np
from fastai.tabular.all import *
from pathlib import Path

# Paths
REPO_PATH = Path("data/Fantasy-Premier-League/data/2025-26")
PLAYERS_FILE = REPO_PATH / "players_raw.csv"
TEAMS_FILE = REPO_PATH / "teams.csv"

def analyze_new_data():
    if not PLAYERS_FILE.exists() or not TEAMS_FILE.exists():
        print(f"Error: Could not find data files at {REPO_PATH}")
        return

    print(f"Loading data from {REPO_PATH}...")
    headers = pd.read_csv(PLAYERS_FILE, index_col=0, nrows=0).columns.tolist()
    players = pd.read_csv(PLAYERS_FILE)
    teams = pd.read_csv(TEAMS_FILE)

    # Map team names
    # teams.csv has 'id' and 'name'
    team_map = teams.set_index('id')['name'].to_dict()
    players['team_name'] = players['team'].map(team_map)

    # Map element_type (Position) - standard FPL mapping
    # 1: GKP, 2: DEF, 3: MID, 4: FWD
    pos_map = {1: 'GKP', 2: 'DEF', 3: 'MID', 4: 'FWD'}
    players['position'] = players['element_type'].map(pos_map)

    # Select columns for model
    # 'now_cost' in vaastav data is usually already scaled or x10? 
    # Let's check a sample value. Raya (id 1) has now_cost=55 (5.5m) or 55? 
    # In the viewed file: Raya now_cost is 58. So it's x10.
    
    players['now_cost'] = players['now_cost'] / 10.0
    
    # Handle missing values
    players['selected_by_percent'] = pd.to_numeric(players['selected_by_percent'], errors='coerce').fillna(0)
    
    cols = [
        'web_name', 'team_name', 'position', 'now_cost', 'total_points', 'selected_by_percent',
        'minutes', 'goals_scored', 'assists', 'clean_sheets', 'goals_conceded',
        'expected_goals', 'expected_assists', 'expected_goal_involvements',
        'ict_index', 'influence', 'creativity', 'threat',
        'form', 'points_per_game', 'bonus', 'bps'
    ]
    df = players[cols].copy()
    
    # Convert object columns to numeric where necessary
    numeric_cols = [
        'expected_goals', 'expected_assists', 'expected_goal_involvements',
        'ict_index', 'influence', 'creativity', 'threat',
        'form', 'points_per_game', 'now_cost', 'selected_by_percent', 'total_points',
        'minutes', 'goals_scored', 'assists', 'clean_sheets', 'goals_conceded', 'bonus', 'bps'
    ]
    
    for col in numeric_cols:
        df[col] = pd.to_numeric(df[col], errors='coerce').fillna(0)

    print("-" * 30)
    print("NEW DATA SAMPLE (Expanded Features):")
    print(df.head())
    print("-" * 30)
    
    print("TOP CORRELATIONS WITH TOTAL_POINTS:")
    correlations = df[numeric_cols].corrwith(df['total_points']).sort_values(ascending=False)
    print(correlations)
    print("-" * 30)

    # Train model
    print("Training FastAI Tabular Learner on 2025-26 Data (Expanded Features)...")
    procs = [Categorify, Normalize]
    y_names = 'total_points'
    cat_names = ['team_name', 'position']
    # Use the identified strong numeric features (excluding total_points itself and direct component stats like goals/assists to avoid leakage if predicting future, 
    # but here we are analyzing "what explains points" so we can include them, OR if we want a predictive model for *future* points we should be careful.
    # The user asked to "reanalyze... to see if any stronger correlations come out". 
    # So fitting a model to explaining total_points with these features is valid for analysis.)
    
    cont_names = [
        'now_cost', 'selected_by_percent', 'minutes', 
        'expected_goals', 'expected_assists', 'ict_index', 'form', 'points_per_game', 'bps'
    ]

    # Filter out players with 0 minutes/points to reduce noise? 
    # Or keep them to let model learn that 0 cost/0 selected = 0 points?
    # Let's keep them but maybe filter very low cost/unowned if needed. 
    # For now, use all.
    
    dls = TabularDataLoaders.from_df(df, path='.', y_names=y_names,
                                       cat_names=cat_names, cont_names=cont_names,
                                       procs=procs, bs=64)

    learn = tabular_learner(dls, metrics=rmse)
    learn.fit_one_cycle(5)

    # Get predictions
    preds, targs = learn.get_preds()
    preds_np = preds.squeeze().numpy()
    targs_np = targs.squeeze().numpy()
    
    model_corr = np.corrcoef(preds_np, targs_np)[0, 1]
    
    print("-" * 30)
    print(f"MODEL RESULTS (2025-26 Data):")
    rmse_val = rmse(preds, targs)
    print(f"RMSE: {float(rmse_val):.2f}")
    print(f"Correlation (Preds vs Actuals): {model_corr:.4f}")
    print("-" * 30)
    
    # Show top predictions
    results_df = pd.DataFrame({
        'Name': dls.valid_ds.items['web_name'],
        'Actual': targs_np,
        'Predicted': preds_np
    })
    print("\nTop Predicted Players vs Actual:")
    print(results_df.sort_values('Predicted', ascending=False).head(10))

if __name__ == "__main__":
    analyze_new_data()
