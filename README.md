# fast-fantasy

A playground for experimenting with FastAI on Fantasy Premier League (FPL) data.

## Quick Start

### 1. Clone the Repository

This project uses a git submodule for FPL data. Clone with submodules:

```bash
git clone --recurse-submodules <your-repo-url>
```

Or if you already cloned without submodules:

```bash
git clone <your-repo-url>
cd fast-fantasy
git submodule init
git submodule update
```

### 2. Create Environment

Ensure you have `mamba` installed:

```bash
mamba env create -f environment.yml
mamba activate fast-fantasy
```

## Data Source

This project uses the [Fantasy-Premier-League](https://github.com/vaastav/Fantasy-Premier-League) dataset as a git submodule located at `data/Fantasy-Premier-League/`.

### Updating FPL Data

To get the latest FPL data:

```bash
cd data/Fantasy-Premier-League
git pull origin master
cd ../..
```

## Usage

### Fetch Additional Data

Run the data fetching script to get the latest FPL API data:

```bash
python fetch_data.py
```

Data will be saved to `data/raw/bootstrap-static.json`.

### Explore with Notebooks

Start Jupyter Lab:

```bash
jupyter lab
```

**Educational Notebooks** (in `notebooks/`):
- `01_data_exploration.ipynb` - Understanding FPL data structure
- `02_feature_engineering.ipynb` - Creating form features
- `03_correlation_analysis.ipynb` - Predicting future performance

**Analysis Scripts**:
- `show_correlations.py` - Analyze correlations with next gameweek points
- `train_future_model.py` - Train predictive models
- `select_team.py` - Team selection optimization

## Key Features

- 📊 **Correlation Analysis**: Identify which stats predict future performance
- 🎯 **Form Features**: Rolling averages (3-game, 5-game) for player form
- 🤖 **Predictive Modeling**: FastAI-based models for points prediction
- 📚 **Educational Notebooks**: Learn FPL data analysis step-by-step

## Dependencies

- `fastai`
- `pandas`
- `numpy`
- `matplotlib`
- `seaborn`
- `scikit-learn`
- `requests`

## More Information

- See [GIT_SUBMODULE_GUIDE.md](GIT_SUBMODULE_GUIDE.md) for detailed submodule usage
- See [notebooks/README.md](notebooks/README.md) for notebook documentation
