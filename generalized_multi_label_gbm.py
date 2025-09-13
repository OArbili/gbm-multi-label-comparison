"""
Generalized Multi-Label GBM Model Comparison
This script uses configuration files to create a flexible framework for comparing
XGBoost and CatBoost models on multi-label classification tasks.
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import yaml
import os
from pathlib import Path
from sklearn.datasets import make_multilabel_classification
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, MinMaxScaler, RobustScaler
from sklearn.metrics import (
    hamming_loss, jaccard_score, f1_score, precision_score, 
    recall_score, accuracy_score, classification_report,
    multilabel_confusion_matrix
)
from sklearn.multioutput import MultiOutputClassifier
from sklearn.feature_selection import SelectKBest, f_classif
import xgboost as xgb
import catboost as cb
import warnings
warnings.filterwarnings('ignore')

class ConfigurableMultiLabelGBM:
    def __init__(self, config_path="config.yaml"):
        """
        Initialize the configurable multi-label GBM comparison
        
        Args:
            config_path (str): Path to the main configuration file
        """
        self.config_path = config_path
        self.config = self.load_config()
        self.features_config = self.load_features_config()
        self.labels_config = self.load_labels_config()
        
        # Data storage
        self.X_train = None
        self.X_test = None
        self.y_train = None
        self.y_test = None
        self.feature_names = None
        self.label_names = None
        self.scaler = None
        
        # Results storage
        self.results = {}
        self.synthetic_data = None
        
        # Set random seed
        np.random.seed(self.config['dataset']['synthetic']['random_state'])
        
    def load_config(self):
        """Load main configuration file"""
        try:
            with open(self.config_path, 'r') as file:
                config = yaml.safe_load(file)
            print(f"Loaded main configuration from {self.config_path}")
            return config
        except FileNotFoundError:
            raise FileNotFoundError(f"Configuration file {self.config_path} not found")
        except yaml.YAMLError as e:
            raise ValueError(f"Error parsing configuration file: {e}")
    
    def load_features_config(self):
        """Load features configuration file"""
        features_config_path = self.config['dataset']['features_config']
        try:
            with open(features_config_path, 'r') as file:
                features_config = yaml.safe_load(file)
            print(f"Loaded features configuration from {features_config_path}")
            return features_config
        except FileNotFoundError:
            raise FileNotFoundError(f"Features configuration file {features_config_path} not found")
    
    def load_labels_config(self):
        """Load labels configuration file"""
        labels_config_path = self.config['dataset']['labels_config']
        try:
            with open(labels_config_path, 'r') as file:
                labels_config = yaml.safe_load(file)
            print(f"Loaded labels configuration from {labels_config_path}")
            return labels_config
        except FileNotFoundError:
            raise FileNotFoundError(f"Labels configuration file {labels_config_path} not found")
    
    def generate_synthetic_data(self):
        """Generate synthetic multi-label data based on configuration"""
        print("\n" + "="*60)
        print("GENERATING SYNTHETIC DATA")
        print("="*60)
        
        synthetic_config = self.config['dataset']['synthetic']
        labels_config = self.labels_config['labels']['definitions']['synthetic']
        
        print(f"Samples: {synthetic_config['n_samples']}")
        print(f"Features: {synthetic_config['n_features']}")
        print(f"Classes: {synthetic_config['n_classes']}")
        print(f"Average labels per sample: {synthetic_config['n_labels']}")
        
        # Generate base synthetic data
        X, y = make_multilabel_classification(
            n_samples=synthetic_config['n_samples'],
            n_features=synthetic_config['n_features'],
            n_classes=synthetic_config['n_classes'],
            n_labels=synthetic_config['n_labels'],
            length=50,
            allow_unlabeled=synthetic_config['allow_unlabeled'],
            sparse=False,
            return_indicator='dense',
            random_state=synthetic_config['random_state']
        )
        
        # Create feature names
        self.feature_names = [f"feature_{i}" for i in range(X.shape[1])]
        
        # Create label names
        if 'names' in labels_config and labels_config['names']:
            self.label_names = labels_config['names'][:y.shape[1]]
        else:
            self.label_names = [f"label_{i}" for i in range(y.shape[1])]
        
        # Create DataFrame for better handling
        X_df = pd.DataFrame(X, columns=self.feature_names)
        y_df = pd.DataFrame(y, columns=self.label_names)
        
        # Save synthetic data
        synthetic_data = pd.concat([X_df, y_df], axis=1)
        synthetic_data_path = self.config['output']['synthetic_data_file']
        synthetic_data.to_csv(synthetic_data_path, index=False)
        print(f"Synthetic data saved to {synthetic_data_path}")
        
        # Split the data
        self.X_train, self.X_test, self.y_train, self.y_test = train_test_split(
            X, y, 
            test_size=synthetic_config['test_size'], 
            random_state=synthetic_config['random_state'],
            stratify=y
        )
        
        print(f"Training set: {self.X_train.shape}")
        print(f"Test set: {self.X_test.shape}")
        
        # Display label distribution
        print("\nLabel distribution in training set:")
        label_dist = pd.DataFrame(self.y_train, columns=self.label_names).sum()
        for label, count in label_dist.items():
            percentage = (count / len(self.y_train)) * 100
            print(f"  {label}: {count} ({percentage:.1f}%)")
        
        return self.X_train, self.X_test, self.y_train, self.y_test
    
    def load_existing_data(self):
        """Load existing dataset from file"""
        data_path = self.config['dataset']['data_path']
        
        if not os.path.exists(data_path):
            raise FileNotFoundError(f"Dataset file {data_path} not found")
        
        print(f"Loading data from {data_path}")
        
        # Load data based on file extension
        if data_path.endswith('.csv'):
            data = pd.read_csv(data_path)
        elif data_path.endswith('.xlsx') or data_path.endswith('.xls'):
            data = pd.read_excel(data_path)
        else:
            raise ValueError("Unsupported file format. Use CSV or Excel files.")
        
        # Extract features and labels based on configuration
        label_columns = self.labels_config['labels']['definitions']['real_dataset']['label_columns']
        
        if not label_columns:
            raise ValueError("Label columns not specified in labels configuration")
        
        # Separate features and labels
        y = data[label_columns].values
        X = data.drop(columns=label_columns).values
        
        self.feature_names = data.drop(columns=label_columns).columns.tolist()
        self.label_names = label_columns
        
        # Split the data
        test_size = self.config['dataset']['synthetic']['test_size']
        random_state = self.config['dataset']['synthetic']['random_state']
        
        self.X_train, self.X_test, self.y_train, self.y_test = train_test_split(
            X, y, test_size=test_size, random_state=random_state, stratify=y
        )
        
        print(f"Loaded dataset with {X.shape[0]} samples and {X.shape[1]} features")
        print(f"Training set: {self.X_train.shape}")
        print(f"Test set: {self.X_test.shape}")
        
        return self.X_train, self.X_test, self.y_train, self.y_test
    
    def preprocess_features(self):
        """Apply feature preprocessing based on configuration"""
        preprocessing_config = self.features_config['features']['preprocessing']
        
        if preprocessing_config['scaling']['enabled']:
            print("Applying feature scaling...")
            scaling_method = preprocessing_config['scaling']['method']
            
            if scaling_method == 'standard':
                self.scaler = StandardScaler()
            elif scaling_method == 'minmax':
                self.scaler = MinMaxScaler()
            elif scaling_method == 'robust':
                self.scaler = RobustScaler()
            else:
                raise ValueError(f"Unknown scaling method: {scaling_method}")
            
            self.X_train = self.scaler.fit_transform(self.X_train)
            self.X_test = self.scaler.transform(self.X_test)
            print(f"Applied {scaling_method} scaling")
        
        # Feature selection if specified
        selection_config = self.features_config['features']['selection']
        if selection_config['method'] == 'selected' and selection_config['selected_features']['indices']:
            indices = selection_config['selected_features']['indices']
            self.X_train = self.X_train[:, indices]
            self.X_test = self.X_test[:, indices]
            self.feature_names = [self.feature_names[i] for i in indices]
            print(f"Selected {len(indices)} features based on configuration")
    
    def train_xgboost_models(self):
        """Train XGBoost models with different configurations"""
        if not self.config['models']['xgboost']['enabled']:
            print("XGBoost models disabled in configuration")
            return {}
        
        print("\n" + "="*60)
        print("TRAINING XGBOOST MODELS")
        print("="*60)
        
        xgb_configs = self.config['models']['xgboost']['configurations']
        xgb_results = {}
        
        for config_name, params in xgb_configs.items():
            print(f"\nTraining XGBoost with {config_name} configuration...")
            
            try:
                # Create MultiOutputClassifier for multi-label classification
                model = MultiOutputClassifier(
                    xgb.XGBClassifier(**params),
                    n_jobs=-1
                )
                
                # Train the model
                model.fit(self.X_train, self.y_train)
                
                # Make predictions
                y_pred = model.predict(self.X_test)
                y_pred_proba = model.predict_proba(self.X_test)
                
                # Calculate metrics
                metrics = self.calculate_metrics(self.y_test, y_pred)
                
                xgb_results[f'XGBoost_{config_name}'] = {
                    'model': model,
                    'predictions': y_pred,
                    'probabilities': y_pred_proba,
                    'metrics': metrics,
                    'config': params
                }
                
                print(f"Results for XGBoost {config_name}:")
                for metric, value in metrics.items():
                    print(f"  {metric}: {value:.4f}")
                    
            except Exception as e:
                print(f"Error training XGBoost with {config_name}: {str(e)}")
                continue
        
        self.results.update(xgb_results)
        return xgb_results
    
    def train_catboost_models(self):
        """Train CatBoost models with different configurations"""
        if not self.config['models']['catboost']['enabled']:
            print("CatBoost models disabled in configuration")
            return {}
        
        print("\n" + "="*60)
        print("TRAINING CATBOOST MODELS")
        print("="*60)
        
        cb_configs = self.config['models']['catboost']['configurations']
        cb_results = {}
        
        for config_name, params in cb_configs.items():
            print(f"\nTraining CatBoost with {config_name} configuration...")
            
            try:
                # Create MultiOutputClassifier for multi-label classification
                model = MultiOutputClassifier(
                    cb.CatBoostClassifier(**params),
                    n_jobs=-1
                )
                
                # Train the model
                model.fit(self.X_train, self.y_train)
                
                # Make predictions
                y_pred = model.predict(self.X_test)
                y_pred_proba = model.predict_proba(self.X_test)
                
                # Calculate metrics
                metrics = self.calculate_metrics(self.y_test, y_pred)
                
                cb_results[f'CatBoost_{config_name}'] = {
                    'model': model,
                    'predictions': y_pred,
                    'probabilities': y_pred_proba,
                    'metrics': metrics,
                    'config': params
                }
                
                print(f"Results for CatBoost {config_name}:")
                for metric, value in metrics.items():
                    print(f"  {metric}: {value:.4f}")
                    
            except Exception as e:
                print(f"Error training CatBoost with {config_name}: {str(e)}")
                continue
        
        self.results.update(cb_results)
        return cb_results
    
    def calculate_metrics(self, y_true, y_pred):
        """Calculate comprehensive metrics for multi-label classification"""
        metrics = {}
        
        # Calculate all configured metrics
        for metric_name in self.config['metrics']:
            try:
                if metric_name == 'hamming_loss':
                    metrics[metric_name] = hamming_loss(y_true, y_pred)
                elif metric_name == 'jaccard_score_micro':
                    metrics[metric_name] = jaccard_score(y_true, y_pred, average='micro')
                elif metric_name == 'jaccard_score_macro':
                    metrics[metric_name] = jaccard_score(y_true, y_pred, average='macro')
                elif metric_name == 'f1_score_micro':
                    metrics[metric_name] = f1_score(y_true, y_pred, average='micro')
                elif metric_name == 'f1_score_macro':
                    metrics[metric_name] = f1_score(y_true, y_pred, average='macro')
                elif metric_name == 'f1_score_weighted':
                    metrics[metric_name] = f1_score(y_true, y_pred, average='weighted')
                elif metric_name == 'precision_micro':
                    metrics[metric_name] = precision_score(y_true, y_pred, average='micro')
                elif metric_name == 'precision_macro':
                    metrics[metric_name] = precision_score(y_true, y_pred, average='macro')
                elif metric_name == 'recall_micro':
                    metrics[metric_name] = recall_score(y_true, y_pred, average='micro')
                elif metric_name == 'recall_macro':
                    metrics[metric_name] = recall_score(y_true, y_pred, average='macro')
                elif metric_name == 'subset_accuracy':
                    metrics[metric_name] = accuracy_score(y_true, y_pred)
            except Exception as e:
                print(f"Error calculating {metric_name}: {str(e)}")
                metrics[metric_name] = np.nan
        
        return metrics
    
    def compare_results(self):
        """Compare results across all models and create visualizations"""
        print("\n" + "="*60)
        print("MODEL COMPARISON RESULTS")
        print("="*60)
        
        if not self.results:
            print("No results to compare. Please train models first.")
            return None
        
        # Create comparison DataFrame
        comparison_data = []
        for model_name, result in self.results.items():
            row = {'Model': model_name}
            row.update(result['metrics'])
            comparison_data.append(row)
        
        comparison_df = pd.DataFrame(comparison_data)
        comparison_df = comparison_df.set_index('Model')
        
        print("\nDetailed Metrics Comparison:")
        print(comparison_df.round(4))
        
        # Save results to CSV
        results_path = self.config['output']['results_csv']
        comparison_df.to_csv(results_path)
        print(f"\nResults saved to '{results_path}'")
        
        # Create visualizations
        self.create_visualizations(comparison_df)
        
        # Find best models for each metric
        print("\nBest Models by Metric:")
        for metric in comparison_df.columns:
            if 'loss' in metric.lower():
                best_model = comparison_df[metric].idxmin()
                best_value = comparison_df[metric].min()
            else:
                best_model = comparison_df[metric].idxmax()
                best_value = comparison_df[metric].max()
            print(f"  {metric}: {best_model} ({best_value:.4f})")
        
        return comparison_df
    
    def create_visualizations(self, comparison_df):
        """Create comprehensive visualizations for model comparison"""
        print("\nCreating visualizations...")
        
        # Set up the plotting style
        plt.style.use('default')
        sns.set_palette("husl")
        
        # Create a figure with multiple subplots
        fig, axes = plt.subplots(2, 2, figsize=(16, 12))
        fig.suptitle('Multi-Label GBM Model Comparison', fontsize=16, fontweight='bold')
        
        # 1. F1 Scores Comparison
        f1_metrics = [col for col in comparison_df.columns if 'f1_score' in col]
        if f1_metrics:
            f1_data = comparison_df[f1_metrics]
            ax1 = axes[0, 0]
            f1_data.T.plot(kind='bar', ax=ax1, width=0.8)
            ax1.set_title('F1 Score Comparison', fontweight='bold')
            ax1.set_ylabel('F1 Score')
            ax1.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
            ax1.tick_params(axis='x', rotation=45)
        
        # 2. Precision and Recall
        precision_recall_metrics = [col for col in comparison_df.columns 
                                  if 'precision' in col or 'recall' in col]
        if precision_recall_metrics:
            pr_data = comparison_df[precision_recall_metrics]
            ax2 = axes[0, 1]
            pr_data.T.plot(kind='bar', ax=ax2, width=0.8)
            ax2.set_title('Precision and Recall Comparison', fontweight='bold')
            ax2.set_ylabel('Score')
            ax2.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
            ax2.tick_params(axis='x', rotation=45)
        
        # 3. Jaccard Score and Subset Accuracy
        other_metrics = [col for col in comparison_df.columns 
                        if 'jaccard_score' in col or 'subset_accuracy' in col]
        if other_metrics:
            other_data = comparison_df[other_metrics]
            ax3 = axes[1, 0]
            other_data.T.plot(kind='bar', ax=ax3, width=0.8)
            ax3.set_title('Jaccard Score and Subset Accuracy', fontweight='bold')
            ax3.set_ylabel('Score')
            ax3.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
            ax3.tick_params(axis='x', rotation=45)
        
        # 4. Hamming Loss (lower is better)
        if 'hamming_loss' in comparison_df.columns:
            ax4 = axes[1, 1]
            hamming_data = comparison_df[['hamming_loss']]
            hamming_data.plot(kind='bar', ax=ax4, width=0.8, color='red', alpha=0.7)
            ax4.set_title('Hamming Loss (Lower is Better)', fontweight='bold')
            ax4.set_ylabel('Hamming Loss')
            ax4.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
            ax4.tick_params(axis='x', rotation=45)
        
        plt.tight_layout()
        plots_path = self.config['output']['plots_file']
        plt.savefig(plots_path, dpi=300, bbox_inches='tight')
        plt.show()
        
        # Create a heatmap for all metrics
        plt.figure(figsize=(14, 8))
        sns.heatmap(comparison_df.T, annot=True, cmap='RdYlBu_r', center=0.5, 
                   fmt='.3f', cbar_kws={'label': 'Score'})
        plt.title('Model Performance Heatmap', fontsize=14, fontweight='bold')
        plt.xlabel('Models')
        plt.ylabel('Metrics')
        plt.tight_layout()
        heatmap_path = self.config['output']['heatmap_file']
        plt.savefig(heatmap_path, dpi=300, bbox_inches='tight')
        plt.show()
        
        print(f"Visualizations saved as '{plots_path}' and '{heatmap_path}'")
    
    def generate_detailed_report(self):
        """Generate a detailed analysis report"""
        print("\n" + "="*60)
        print("GENERATING DETAILED REPORT")
        print("="*60)
        
        report_lines = []
        report_lines.append("# Multi-Label GBM Model Comparison Report\n")
        
        # Dataset information
        report_lines.append("## Dataset Information\n")
        if self.config['dataset']['synthetic']['generate']:
            report_lines.append("**Dataset Type:** Synthetic")
            report_lines.append(f"**Number of Samples:** {self.config['dataset']['synthetic']['n_samples']}")
            report_lines.append(f"**Number of Features:** {self.config['dataset']['synthetic']['n_features']}")
            report_lines.append(f"**Number of Classes:** {self.config['dataset']['synthetic']['n_classes']}")
            report_lines.append(f"**Average Labels per Sample:** {self.config['dataset']['synthetic']['n_labels']}")
        else:
            report_lines.append(f"**Dataset Type:** Real dataset from {self.config['dataset']['data_path']}")
        
        report_lines.append(f"**Training Set Size:** {self.X_train.shape}")
        report_lines.append(f"**Test Set Size:** {self.X_test.shape}\n")
        
        # Model configurations
        report_lines.append("## Model Configurations\n")
        
        if self.config['models']['xgboost']['enabled']:
            report_lines.append("### XGBoost Models")
            for config_name, params in self.config['models']['xgboost']['configurations'].items():
                report_lines.append(f"- **{config_name}:** {params}")
        
        if self.config['models']['catboost']['enabled']:
            report_lines.append("\n### CatBoost Models")
            for config_name, params in self.config['models']['catboost']['configurations'].items():
                report_lines.append(f"- **{config_name}:** {params}")
        
        # Results summary
        if self.results:
            report_lines.append("\n## Results Summary\n")
            comparison_data = []
            for model_name, result in self.results.items():
                row = {'Model': model_name}
                row.update(result['metrics'])
                comparison_data.append(row)
            
            comparison_df = pd.DataFrame(comparison_data)
            comparison_df = comparison_df.set_index('Model')
            
            report_lines.append("### Performance Metrics\n")
            report_lines.append(comparison_df.round(4).to_string())
            
            # Best models
            report_lines.append("\n### Best Models by Metric\n")
            for metric in comparison_df.columns:
                if 'loss' in metric.lower():
                    best_model = comparison_df[metric].idxmin()
                    best_value = comparison_df[metric].min()
                else:
                    best_model = comparison_df[metric].idxmax()
                    best_value = comparison_df[metric].max()
                report_lines.append(f"- **{metric}:** {best_model} ({best_value:.4f})")
        
        # Save report
        report_content = "\n".join(report_lines)
        with open("model_comparison_report.md", "w") as f:
            f.write(report_content)
        
        print("Detailed report saved as 'model_comparison_report.md'")
        return report_content
    
    def run_complete_pipeline(self):
        """Run the complete comparison pipeline"""
        print("="*80)
        print("CONFIGURABLE MULTI-LABEL GBM MODEL COMPARISON")
        print("="*80)
        
        try:
            # Load or generate data
            if self.config['dataset']['synthetic']['generate']:
                self.generate_synthetic_data()
            else:
                self.load_existing_data()
            
            # Preprocess features
            self.preprocess_features()
            
            # Train models
            self.train_xgboost_models()
            self.train_catboost_models()
            
            # Compare results
            comparison_df = self.compare_results()
            
            # Generate detailed report
            self.generate_detailed_report()
            
            print("\n" + "="*80)
            print("PIPELINE COMPLETED SUCCESSFULLY!")
            print("="*80)
            
            return comparison_df
            
        except Exception as e:
            print(f"Error in pipeline execution: {str(e)}")
            raise

def main():
    """Main function to run the configurable multi-label GBM comparison"""
    try:
        # Create comparison instance
        comparison = ConfigurableMultiLabelGBM()
        
        # Run complete pipeline
        results = comparison.run_complete_pipeline()
        
        return results
        
    except Exception as e:
        print(f"Error in main execution: {str(e)}")
        return None

if __name__ == "__main__":
    results = main()
