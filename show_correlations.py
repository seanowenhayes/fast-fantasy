
import pandas as pd
from pathlib import Path

# Paths
REPO_PATH = Path("data/Fantasy-Premier-League/data/2025-26")
MERGED_GW_FILE = REPO_PATH / "gws" / "merged_gw.csv"

def show_correlations(future_gws=5):
    """
    Calculate correlations between current gameweek stats and future points.
    
    Args:
        future_gws: Number of gameweeks ahead to predict (default=1)
    """
    if not MERGED_GW_FILE.exists():
        print(f"Error: Could not find data file at {MERGED_GW_FILE}")
        return

    # Load gameweek-by-gameweek data
    df = pd.read_csv(MERGED_GW_FILE)
    
    # Sort by player name and gameweek
    df = df.sort_values(['name', 'GW']).reset_index(drop=True)
    
    # Create form features: average points over last N games
    df['form_last_3'] = df.groupby('name')['total_points'].transform(
        lambda x: x.rolling(window=3, min_periods=1).mean()
    )
    df['form_last_5'] = df.groupby('name')['total_points'].transform(
        lambda x: x.rolling(window=5, min_periods=1).mean()
    )
    
    # Create target: points N gameweeks in the future
    df['target_points'] = df.groupby('name')['total_points'].shift(-future_gws)
    
    # Remove rows where we don't have future data
    df = df.dropna(subset=['target_points'])
    
    # Select numeric columns for correlation analysis
    # Exclude non-numeric and identifier columns
    exclude_cols = ['name', 'position', 'team', 'kickoff_time', 'opponent_team', 
                    'GW', 'target_points', 'total_points', 'element', 'fixture', 
                    'round', 'modified', 'was_home']
    
    numeric_cols = [col for col in df.columns 
                   if col not in exclude_cols 
                   and pd.api.types.is_numeric_dtype(df[col])]
    
    # Convert to numeric and fill NaN
    for col in numeric_cols:
        df[col] = pd.to_numeric(df[col], errors='coerce').fillna(0)
    
    print(f"\nCORRELATIONS WITH NEXT {future_gws} GAMEWEEK POINTS:")
    print(f"(Based on {len(df)} player-gameweek observations)\n")
    
    correlations = df[numeric_cols].corrwith(df['target_points']).sort_values(ascending=False)
    print(correlations)

if __name__ == "__main__":
    show_correlations(future_gws=1)
