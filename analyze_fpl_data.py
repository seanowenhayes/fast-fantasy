
import pandas as pd
import json
import numpy as np
from fastai.tabular.all import *

try:
    # Load data
    with open('data/raw/bootstrap-static.json', 'r') as f:
        data = json.load(f)

    elements = pd.DataFrame(data['elements'])
    teams = pd.DataFrame(data['teams'])
    types = pd.DataFrame(data['element_types'])

    # Preprocessing
    elements['team_name'] = elements.team.map(teams.set_index('id').name)
    elements['position'] = elements.element_type.map(types.set_index('id').singular_name)

    # Select columns
    cols = ['web_name', 'team_name', 'position', 'now_cost', 'total_points', 'selected_by_percent']
    df = elements[cols].copy()

    # Adjust scales
    df['now_cost'] = df['now_cost'] / 10
    df['selected_by_percent'] = pd.to_numeric(df['selected_by_percent'], errors='coerce').fillna(0)

    print("-" * 30)
    print("DATA CORRELATIONS:")
    print(df[['total_points', 'now_cost', 'selected_by_percent']].corr())
    print("-" * 30)

    # Train model
    print("Training FastAI Tabular Learner...")
    procs = [Categorify, Normalize]
    y_names = 'total_points'
    cat_names = ['team_name', 'position']
    cont_names = ['now_cost', 'selected_by_percent']

    dls = TabularDataLoaders.from_df(df, path='.', y_names=y_names,
                                       cat_names=cat_names, cont_names=cont_names,
                                       procs=procs, bs=64)

    learn = tabular_learner(dls, metrics=rmse)
    learn.fit_one_cycle(5)

    # Get predictions
    preds, targs = learn.get_preds()
    
    # Calculate Correlation between Predictions and Actuals
    preds_np = preds.squeeze().numpy()
    targs_np = targs.squeeze().numpy()
    
    model_corr = np.corrcoef(preds_np, targs_np)[0, 1]
    
    print("-" * 30)
    print(f"MODEL RESULTS:")
    print(f"RMSE: {rmse(preds, targs):.2f}")
    print(f"Correlation (Preds vs Actuals): {model_corr:.4f}")
    print("-" * 30)
    
    # Show a few examples
    results_df = pd.DataFrame({'Actual': targs_np, 'Predicted': preds_np})
    print("\nSample Predictions:")
    print(results_df.head())

except Exception as e:
    print(f"An error occurred: {e}")
