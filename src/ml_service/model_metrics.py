"""
Model Metrics and Evaluation Module
Provides comprehensive metrics for Random Forest model evaluation
"""

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report,
    roc_auc_score,
    hamming_loss
)
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split

class ModelMetrics:
    """Calculate and report comprehensive metrics for model evaluation"""
    
    @staticmethod
    def calculate_metrics(y_true, y_pred, y_pred_proba=None, model_name="Model"):
        """
        Calculate comprehensive metrics for model evaluation
        
        Parameters:
        -----------
        y_true : array-like
            True labels
        y_pred : array-like
            Predicted labels
        y_pred_proba : array-like, optional
            Prediction probabilities (for AUC calculation)
        model_name : str
            Name of the model for display
            
        Returns:
        --------
        dict : Dictionary containing all metrics
        """
        metrics = {}
        
        # Basic accuracy metrics
        metrics['accuracy'] = accuracy_score(y_true, y_pred)
        metrics['precision_macro'] = precision_score(y_true, y_pred, average='macro', zero_division=0)
        metrics['precision_weighted'] = precision_score(y_true, y_pred, average='weighted', zero_division=0)
        metrics['recall_macro'] = recall_score(y_true, y_pred, average='macro', zero_division=0)
        metrics['recall_weighted'] = recall_score(y_true, y_pred, average='weighted', zero_division=0)
        metrics['f1_macro'] = f1_score(y_true, y_pred, average='macro', zero_division=0)
        metrics['f1_weighted'] = f1_score(y_true, y_pred, average='weighted', zero_division=0)
        metrics['hamming_loss'] = hamming_loss(y_true, y_pred)
        
        # Calculate AUC if probabilities are provided
        if y_pred_proba is not None:
            try:
                if len(np.unique(y_true)) == 2:
                    metrics['roc_auc'] = roc_auc_score(y_true, y_pred_proba[:, 1])
                else:
                    metrics['roc_auc_ovo'] = roc_auc_score(y_true, y_pred_proba, multi_class='ovo', zero_division=0)
                    metrics['roc_auc_ovr'] = roc_auc_score(y_true, y_pred_proba, multi_class='ovr', zero_division=0)
            except Exception as e:
                print(f"⚠️  Could not calculate AUC: {e}")
        
        return metrics
    
    @staticmethod
    def print_metrics(metrics, model_name="Model", dataset_name="Test Set"):
        """
        Pretty print metrics to terminal
        
        Parameters:
        -----------
        metrics : dict
            Dictionary of metrics from calculate_metrics
        model_name : str
            Name of the model
        dataset_name : str
            Name of the dataset (e.g., "Test Set", "Validation Set")
        """
        print(f"\n{'='*70}")
        print(f"  {model_name} - {dataset_name} Performance Metrics")
        print(f"{'='*70}")
        
        print(f"\n  📊 Core Metrics:")
        print(f"     • Accuracy:              {metrics['accuracy']*100:>7.2f}%")
        
        print(f"\n  🎯 Precision (how many predicted positives are actually correct):")
        print(f"     • Macro Average:         {metrics['precision_macro']*100:>7.2f}%")
        print(f"     • Weighted Average:      {metrics['precision_weighted']*100:>7.2f}%")
        
        print(f"\n  🔍 Recall (how many actual positives are correctly identified):")
        print(f"     • Macro Average:         {metrics['recall_macro']*100:>7.2f}%")
        print(f"     • Weighted Average:      {metrics['recall_weighted']*100:>7.2f}%")
        
        print(f"\n  ⚖️  F1-Score (harmonic mean of precision & recall):")
        print(f"     • Macro Average:         {metrics['f1_macro']*100:>7.2f}%")
        print(f"     • Weighted Average:      {metrics['f1_weighted']*100:>7.2f}%")
        
        print(f"\n  📈 Other Metrics:")
        print(f"     • Hamming Loss:          {metrics['hamming_loss']*100:>7.2f}%")
        
        if 'roc_auc' in metrics:
            print(f"     • ROC AUC (Binary):      {metrics['roc_auc']*100:>7.2f}%")
        if 'roc_auc_ovo' in metrics:
            print(f"     • ROC AUC (OvO):         {metrics['roc_auc_ovo']*100:>7.2f}%")
        if 'roc_auc_ovr' in metrics:
            print(f"     • ROC AUC (OvR):         {metrics['roc_auc_ovr']*100:>7.2f}%")
        
        print(f"\n{'='*70}\n")
    
    @staticmethod
    def test_max_depth_configurations(X_train, X_test, y_train, y_test, 
                                     max_depth_values=None, n_estimators=100,
                                     label_encoder=None):
        """
        Test multiple max_depth configurations and compare performance
        
        Parameters:
        -----------
        X_train, X_test : array-like
            Training and test features
        y_train, y_test : array-like
            Training and test labels
        max_depth_values : list, optional
            List of max_depth values to test (default: [5, 10, 15, 20, 25, 30, None])
        n_estimators : int
            Number of trees in Random Forest
        label_encoder : optional
            Label encoder for getting class names
            
        Returns:
        --------
        dict : Best configuration and all results
        """
        if max_depth_values is None:
            max_depth_values = [5, 10, 15, 20, 25, 30, None]
        
        results = []
        best_model = None
        best_metrics = None
        best_depth = None
        best_f1 = 0
        
        print(f"\n{'='*70}")
        print(f"  Testing Random Forest Configurations")
        print(f"  Total Trees (n_estimators): {n_estimators}")
        print(f"{'='*70}\n")
        
        for max_depth in max_depth_values:
            print(f"  ⏳ Testing max_depth = {max_depth}...", end=" ", flush=True)
            
            model = RandomForestClassifier(
                n_estimators=n_estimators,
                max_depth=max_depth,
                random_state=42,
                n_jobs=-1
            )
            model.fit(X_train, y_train)
            
            # Make predictions
            y_pred = model.predict(X_test)
            y_pred_proba = model.predict_proba(X_test)
            
            # Calculate metrics
            metrics = ModelMetrics.calculate_metrics(y_test, y_pred, y_pred_proba)
            
            result = {
                'max_depth': max_depth,
                'model': model,
                'metrics': metrics,
                'y_pred': y_pred,
                'y_pred_proba': y_pred_proba
            }
            results.append(result)
            
            # Track best model
            current_f1 = metrics['f1_weighted']
            if current_f1 > best_f1:
                best_f1 = current_f1
                best_model = model
                best_metrics = metrics
                best_depth = max_depth
            
            print(f"✓ (Accuracy: {metrics['accuracy']*100:.2f}%, F1: {current_f1*100:.2f}%)")
        
        # Print comparison table
        print(f"\n{'='*70}")
        print(f"  Configuration Comparison Summary")
        print(f"{'='*70}\n")
        print(f"  {'Max Depth':<12} {'Accuracy':<12} {'Precision':<12} {'Recall':<12} {'F1-Score':<12}")
        print(f"  {'-'*60}")
        
        for result in results:
            depth_str = str(result['max_depth']) if result['max_depth'] is not None else "Unlimited"
            print(f"  {depth_str:<12} {result['metrics']['accuracy']*100:>10.2f}% {result['metrics']['precision_weighted']*100:>10.2f}% "
                  f"{result['metrics']['recall_weighted']*100:>10.2f}% {result['metrics']['f1_weighted']*100:>10.2f}%")
        
        print(f"  {'-'*60}")
        best_depth_str = str(best_depth) if best_depth is not None else "Unlimited"
        print(f"  🏆 BEST: max_depth = {best_depth_str} (F1: {best_f1*100:.2f}%)\n")
        
        return {
            'best_model': best_model,
            'best_metrics': best_metrics,
            'best_max_depth': best_depth,
            'all_results': results
        }
