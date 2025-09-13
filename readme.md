# Multi-Label GBM Hyperparameter Optimization Guide

This guide explains how to use the enhanced multi-label GBM comparison system with Optuna hyperparameter optimization and 5-fold cross-validation.

## Overview

The `multi_label_gbm_comparison_optimized.py` script provides advanced hyperparameter optimization capabilities using:

- **Optuna**: Bayesian optimization framework for efficient hyperparameter search
- **5-Fold Cross-Validation**: Robust model evaluation with stratified sampling
- **Multi-Label Support**: Specialized handling for multi-label classification tasks
- **Data Reuse**: Smart loading of existing synthetic data to avoid regeneration

## Key Features

### 1. Hyperparameter Optimization
- Uses Tree-structured Parzen Estimator (TPE) sampler for efficient search
- Configurable number of trials per model
- Automatic parameter importance analysis
- Convergence tracking and visualization

### 2. Cross-Validation Strategy
- 5-fold stratified cross-validation
- Custom multi-label AUC scorer
- Robust handling of edge cases (empty labels, single class)
- Fallback mechanisms for failed folds

### 3. Model Support
- **XGBoost**: Multiple objectives (binary:logistic, reg:logistic)
- **CatBoost**: Multiple loss functions (Logloss, CrossEntropy)
- Extensible architecture for adding new models

### 4. Data Management
- Automatic detection and loading of existing synthetic data
- Configurable data generation parameters
- Support for both basic and advanced synthetic data generation

## Usage

### Basic Usage

```python
from multi_label_gbm_comparison_optimized import OptimizedMultiLabelGBMComparison

# Create comparison instance
comparison = OptimizedMultiLabelGBMComparison()

# Run optimization with default settings (50 trials per model)
results = comparison.run_optimization_comparison(n_trials=50)
```

### Advanced Usage

```python
# Custom configuration
comparison = OptimizedMultiLabelGBMComparison(
    config_path="custom_config.yaml",
    features_config_path="custom_features.yaml",
    labels_config_path="custom_labels.yaml"
)

# Run with more trials for better optimization
results = comparison.run_optimization_comparison(n_trials=100)

# Access detailed results
for model_name, result in comparison.results.items():
    print(f"{model_name}:")
    print(f"  Best CV Score: {result['cv_score']:.4f}")
    print(f"  Best Parameters: {result['best_params']}")
    print(f"  Test AUC Macro: {result['auc_metrics']['auc_macro']:.4f}")
```

### Individual Model Optimization

```python
# Optimize only XGBoost models
comparison.generate_or_load_synthetic_data()
study, model = comparison.optimize_xgboost('binary:logistic', n_trials=100)

# Optimize only CatBoost models
study, model = comparison.optimize_catboost('Logloss', n_trials=100)
```

## Configuration

### Hyperparameter Search Spaces

The optimization uses the following search spaces:

#### XGBoost Parameters
- `max_depth`: [3, 10] (integer)
- `learning_rate`: [0.01, 0.3] (log scale)
- `n_estimators`: [50, 300] (integer)
- `subsample`: [0.6, 1.0] (float)
- `colsample_bytree`: [0.6, 1.0] (float)
- `reg_alpha`: [1e-8, 10.0] (log scale)
- `reg_lambda`: [1e-8, 10.0] (log scale)
- `min_child_weight`: [1, 10] (integer)

#### CatBoost Parameters
- `iterations`: [50, 300] (integer)
- `depth`: [3, 10] (integer)
- `learning_rate`: [0.01, 0.3] (log scale)
- `l2_leaf_reg`: [1e-8, 10.0] (log scale)
- `border_count`: [32, 255] (integer)
- `bagging_temperature`: [0.0, 1.0] (float)
- `random_strength`: [1e-8, 10.0] (log scale)

### Configuration File Updates

Add optimization settings to your `config.yaml`:

```yaml
# Hyperparameter Optimization Configuration
optimization:
  enabled: true
  n_trials: 100  # Number of optimization trials per model
  timeout: 3600  # Maximum optimization time in seconds (1 hour)
  cv_folds: 5    # Number of cross-validation folds
  scoring_metric: "roc_auc_macro"  # Primary optimization metric
  direction: "maximize"  # Optimization direction
  
  # XGBoost hyperparameter ranges
  xgboost:
    max_depth: [3, 10]
    learning_rate: [0.01, 0.3]  # log scale
    n_estimators: [50, 300]
    subsample: [0.6, 1.0]
    colsample_bytree: [0.6, 1.0]
    reg_alpha: [1e-8, 10.0]  # log scale
    reg_lambda: [1e-8, 10.0]  # log scale
    min_child_weight: [1, 10]
  
  # CatBoost hyperparameter ranges
  catboost:
    iterations: [50, 300]
    depth: [3, 10]
    learning_rate: [0.01, 0.3]  # log scale
    l2_leaf_reg: [1e-8, 10.0]  # log scale
    border_count: [32, 255]
    bagging_temperature: [0.0, 1.0]
    random_strength: [1e-8, 10.0]  # log scale
```

## Output Files

The optimization process generates several output files organized in folders:

### 1. Main Results (in `output/` folder)
- `output/optimized_model_comparison_results.csv`: Detailed comparison of all optimized models
- `output/optimization_results_plots.png`: Comprehensive visualization including:
  - CV vs Test performance scatter plot
  - AUC metrics comparison
  - Model ranking by average performance
  - Optimization convergence plots
  - Parameter importance analysis
  - CV score distribution
- `output/optimization_report.md`: Detailed markdown report with:
  - Dataset information
  - Optimization settings
  - Best model summary
  - Detailed results for each model
  - Complete results table

### 2. Saved Models and Studies (in `optimization_results/` folder)
- `optimization_results/`: Directory containing:
  - `{model_name}_study.pkl`: Optuna study objects
  - `{model_name}_best_params.yaml`: Best parameters in YAML format
  - `{model_name}_model.pkl`: Trained models with best parameters

## Performance Considerations

### Optimization Time
- Each trial typically takes 1-10 seconds depending on model complexity
- Total optimization time: `n_trials × n_models × avg_trial_time`
- Use fewer trials for quick experiments, more for production

### Memory Usage
- Models and studies are kept in memory during optimization
- Large datasets may require memory management
- Consider using smaller datasets for initial optimization

### Computational Resources
- Utilizes all available CPU cores (`n_jobs=-1`)
- GPU acceleration available for XGBoost (if configured)
- CatBoost automatically uses available resources

## Best Practices

### 1. Trial Budget
- Start with 50 trials for quick experiments
- Use 100-200 trials for production optimization
- Monitor convergence to determine optimal trial count

### 2. Cross-Validation
- 5-fold CV provides good balance between reliability and speed
- Increase folds for smaller datasets
- Decrease folds for very large datasets

### 3. Data Reuse
- The system automatically reuses existing synthetic data
- Set `force_regenerate=True` to generate fresh data
- Ensure data consistency across optimization runs

### 4. Parameter Ranges
- Default ranges work well for most cases
- Narrow ranges for faster convergence
- Widen ranges for more thorough exploration

## Troubleshooting

### Common Issues

1. **Memory Errors**
   - Reduce dataset size
   - Decrease number of trials
   - Use fewer CV folds

2. **Slow Optimization**
   - Reduce trial count
   - Use simpler models
   - Narrow parameter ranges

3. **Poor Performance**
   - Check data quality
   - Verify label distribution
   - Increase trial count

4. **Convergence Issues**
   - Monitor optimization plots
   - Increase trial budget
   - Check parameter ranges

### Error Handling
- Failed trials are automatically skipped
- Fallback mechanisms for CV failures
- Graceful handling of edge cases

## Advanced Features

### Custom Scorers
```python
def custom_scorer(y_true, y_pred_proba):
    # Implement custom scoring logic
    return score

comparison.multilabel_auc_scorer = custom_scorer
```

### Study Continuation
```python
# Load existing study
import joblib
study = joblib.load('optimization_results/XGBoost_binary_logistic_optimized_study.pkl')

# Continue optimization
study.optimize(objective, n_trials=50)
```

### Parameter Analysis
```python
import optuna

# Get parameter importance
study = comparison.optimization_results['XGBoost_binary_logistic_optimized']['study']
importance = optuna.importance.get_param_importances(study)
print(importance)
```

## Integration with Existing Workflow

The optimized comparison system is designed to work alongside the existing comparison script:

1. Use `multi_label_gbm_comparison.py` for quick comparisons
2. Use `multi_label_gbm_comparison_optimized.py` for thorough optimization
3. Both scripts share the same configuration and data files
4. Results are compatible and can be compared

## Conclusion

The hyperparameter optimization system provides a robust and efficient way to find optimal parameters for multi-label GBM models. By combining Optuna's advanced optimization algorithms with proper cross-validation, it ensures reliable and reproducible results while minimizing computational overhead.
