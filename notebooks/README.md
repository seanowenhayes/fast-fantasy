# FPL Data Analysis - Educational Notebooks

This series of Jupyter notebooks provides a comprehensive, educational walkthrough of Fantasy Premier League (FPL) data analysis and predictive modeling.

## 📚 Notebooks Overview

### [01_data_exploration.ipynb](01_data_exploration.ipynb)
**Understanding the Data**

Learn about:
- FPL data structure and organization
- Key statistics and metrics
- Data quality assessment
- Basic exploratory analysis

**Key Concepts**: Data loading, pandas basics, data inspection

---

### [02_feature_engineering.ipynb](02_feature_engineering.ipynb)
**Creating Powerful Features**

Learn about:
- Rolling averages and form calculation
- Time-series feature engineering
- The concept of `min_periods`
- Comparing different form windows (3-game vs 5-game)

**Key Concepts**: Rolling windows, groupby operations, feature creation

**New Features Created**:
- `form_last_3`: 3-game rolling average of points
- `form_last_5`: 5-game rolling average of points

---

### [03_correlation_analysis.ipynb](03_correlation_analysis.ipynb)
**Predicting Future Performance**

Learn about:
- Time-lagged prediction (predicting the future)
- Creating target variables with `.shift()`
- Calculating and interpreting correlations
- Identifying the best predictors

**Key Findings**:
- **Top Predictors**: minutes (0.544), starts (0.506), form_last_5 (0.490)
- Form features rank in top 4 predictors
- Practical application: building a prediction score

**Key Concepts**: Correlation analysis, predictive modeling, feature importance

---

## 🚀 Getting Started

### Prerequisites
```bash
pip install pandas numpy matplotlib seaborn scikit-learn jupyter
```

### Running the Notebooks

1. **Start Jupyter**:
   ```bash
   jupyter notebook
   ```

2. **Navigate to the notebooks folder**

3. **Run notebooks in order** (01 → 02 → 03)

### Data Requirements

Notebooks expect data at:
```
data/Fantasy-Premier-League/data/2025-26/gws/merged_gw.csv
```

## 📊 What You'll Learn

### Data Science Skills
- ✅ Data exploration and visualization
- ✅ Feature engineering for time-series data
- ✅ Correlation analysis
- ✅ Predictive modeling concepts

### FPL-Specific Insights
- ✅ Which stats predict future performance
- ✅ How to measure player form
- ✅ Making data-driven transfer decisions
- ✅ Understanding underlying vs. actual stats

## 🎯 Key Takeaways

### Top Predictors of Next Gameweek Performance
1. **minutes** (0.544) - Playing time is crucial
2. **starts** (0.506) - Starting matches matters
3. **form_last_5** (0.490) - Recent form is highly predictive
4. **form_last_3** (0.483) - Short-term form also strong
5. **ict_index** (0.442) - Overall influence metric

### Surprising Findings
- Defensive metrics are stronger predictors than expected
- Actual goals/assists have lower correlation than expected stats
- Form features we engineered are among the TOP predictors!

## 📖 Educational Approach

Each notebook includes:
- 📝 Clear explanations of concepts
- 💡 Code examples with comments
- 📊 Visualizations to illustrate ideas
- 🔑 Key takeaways and insights
- 🎓 Learning objectives

## 🔗 Next Steps

After completing these notebooks, you can:
- Build your own predictive models
- Create custom scoring systems
- Experiment with different features
- Apply these techniques to other time-series data

## 📝 Notes

- Notebooks are designed to be educational and self-contained
- Code is heavily commented for learning purposes
- Visualizations help illustrate key concepts
- Each notebook builds on the previous one

---

**Happy Learning! 🚀⚽**
