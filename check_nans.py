
import pandas as pd
import json
import os

try:
    with open('data/raw/bootstrap-static.json', 'r') as f:
        data = json.load(f)

    elements = pd.DataFrame(data['elements'])
    
    # Check for NaNs
    cols = ['now_cost', 'selected_by_percent']
    df = elements[cols].copy()
    
    # Preprocessing identical to notebook
    df['now_cost'] = df['now_cost'] / 10
    df['selected_by_percent'] = pd.to_numeric(df['selected_by_percent'], errors='coerce')
    
    print("Missing values:")
    print(df.isnull().sum())
    
except Exception as e:
    print(f"Error checking data: {e}")
