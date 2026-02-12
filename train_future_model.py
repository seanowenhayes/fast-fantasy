
import pandas as pd
import numpy as np
from fastai.tabular.all import *
from pathlib import Path

# Paths
REPO_PATH = Path("data/Fantasy-Premier-League/data/2025-26")
MERGED_GW_FILE = REPO_PATH / "gws/merged_gw.csv"
TEAMS_FILE = REPO_PATH / "teams.csv"

def train_future_predictor():
    if not MERGED_GW_FILE.exists() or not TEAMS_FILE.exists():
        print(f"Error: Could not find data files at {REPO_PATH}")
        return

    print("Loading data...")
    gw_df = pd.read_csv(MERGED_GW_FILE)
    teams_df = pd.read_csv(TEAMS_FILE)

    # 1. Enrich with Team Strength
    # Map team names to strength
    team_strength_map = teams_df.set_index('name')['strength'].to_dict()
    # Map team IDs to strength (for opponent)
    team_id_strength_map = teams_df.set_index('id')['strength'].to_dict()

    gw_df['team_strength'] = gw_df['team'].map(team_strength_map)
    gw_df['opponent_strength'] = gw_df['opponent_team'].map(team_id_strength_map)

    # 2. Feature Engineering: Lagged Features
    # Sort by player and gameweek to ensure correct shifting
    gw_df = gw_df.sort_values(by=['name', 'GW'])

    # Define columns to lag
    lag_cols = ['total_points', 'minutes', 'bps', 'ict_index', 'selected', 'transfers_balance']
    
    # Create lag features
    for col in lag_cols:
        gw_df[f'last_{col}'] = gw_df.groupby('name')[col].shift(1)
        # Average of last 3 GWs (Rolling mean)
        gw_df[f'avg_3_{col}'] = gw_df.groupby('name')[col].shift(1).rolling(window=3, min_periods=1).mean()

    # Drop rows with NaNs (GW1 and players with insufficient history)
    gw_df = gw_df.dropna().reset_index(drop=True)

    # 3. Clean and Prep
    # Convert 'was_home' to boolean/int
    gw_df['was_home'] = gw_df['was_home'].astype(int)
    
    # Select Features for Model
    # We want to predict 'total_points' using ONLY past information + current fixture info (home/away, difficulty)
    
    cont_names = [
        'last_total_points', 'avg_3_total_points',
        'last_minutes', 'avg_3_minutes',
        'last_bps', 'avg_3_bps',
        'last_ict_index', 'avg_3_ict_index',
        'last_selected', 'last_transfers_balance',
        'team_strength', 'opponent_strength'
    ]
    
    cat_names = ['was_home', 'position', 'team'] # 'team' capture specific team effects beyond strength
    
    y_name = 'total_points'
    
    # Split by time: Train on GW 1-20, Valid on 21+
    # 'GW' column exists. Let's check max GW.
    max_gw = gw_df['GW'].max()
    split_gw = int(max_gw * 0.8) # 80-20 split
    
    train_mask = gw_df['GW'] <= split_gw
    valid_mask = gw_df['GW'] > split_gw
    
    splits = (list(gw_df[train_mask].index), list(gw_df[valid_mask].index))
    
    print(f"Training on GW 1-{split_gw}, Validating on GW {split_gw+1}-{max_gw}")
    print(f"Train Size: {len(splits[0])}, Valid Size: {len(splits[1])}")

    # Create Dataloaders
    # We explicitly pass the splits so it doesn't shuffle time
    dls = TabularDataLoaders.from_df(gw_df, path='.', y_names=y_name,
                                     cat_names=cat_names, cont_names=cont_names,
                                     procs=[Categorify, FillMissing, Normalize],
                                     splits=splits, bs=64)

    # Train
    learn = tabular_learner(dls, metrics=rmse)
    learn.fit_one_cycle(5, 1e-2)

    # Evaluate
    preds, targs = learn.get_preds()
    score = rmse(preds, targs)
    print(f"Validation RMSE: {float(score):.2f}")
    
    # Show some examples
    # Use dls.valid.items to ensure we have the exact rows used for prediction
    valid_df = dls.valid.items.copy()
    valid_df['Predicted'] = preds.numpy().flatten()
    
    valid_df.to_csv("predictions.csv", index=False)
    print("Predictions saved to predictions.csv")
    
    print("\nTop Predicted Performances for Validation Set (Actual vs Predicted):")
    print(valid_df[['name', 'GW', 'total_points', 'Predicted']].sort_values(by='Predicted', ascending=False).head(15))
    
    # Analysis of "Team Strength" impact
    print("\nCorrelation of Features with Target:")
    print(gw_df[cont_names + ['total_points']].corrwith(gw_df['total_points']).sort_values(ascending=False))

if __name__ == "__main__":
    train_future_predictor()
