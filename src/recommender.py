"""
Supply Chain Recommendation Engine
This is the heart of our system - where the magic happens!
"""

import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestRegressor
from typing import Dict, List, Tuple, Optional
import logging
import joblib
from datetime import datetime

from .utils import (
    calculate_stockout_risk,
    generate_reorder_recommendation,
    calculate_supplier_score,
    safe_divide,
    CRITICAL_STOCK_THRESHOLD,
    OPTIMAL_STOCK_THRESHOLD
)

logger = logging.getLogger(__name__)


class SupplyChainRecommender:
    """
    A comprehensive recommendation engine for supply chain optimization.
    
    This class provides intelligent recommendations for:
    - Inventory reordering
    - Supplier selection
    - Route optimization
    - Risk mitigation
    """
    
    def __init__(self, config: Optional[Dict] = None):
        """
        Initialize the recommender with optional configuration.
        
        Args:
            config: Dictionary with configuration parameters
        """
        self.config = config or {}
        self.scaler = StandardScaler()
        self.demand_model = None
        self.is_trained = False
        
        # Default thresholds that can be customized
        self.thresholds = {
            'critical_stock': self.config.get('critical_stock', CRITICAL_STOCK_THRESHOLD),
            'optimal_stock': self.config.get('optimal_stock', OPTIMAL_STOCK_THRESHOLD),
            'high_defect_rate': self.config.get('high_defect_rate', 5.0),
            'long_lead_time': self.config.get('long_lead_time', 14)
        }
        
        logger.info("Supply Chain Recommender initialized")
    
    
    def fit(self, df: pd.DataFrame, target_col: str = 'Order_quantities'):
        """
        Train the demand forecasting model.
        This learns patterns from historical data.
        
        Args:
            df: Training data
            target_col: Column to predict
        """
        logger.info("Training demand forecasting model...")
        
        try:
            # Select features for training
            feature_cols = self._select_features(df)
            
            if target_col not in df.columns:
                logger.warning(f"Target column {target_col} not found. Skipping training.")
                return
            
            X = df[feature_cols].fillna(0)
            y = df[target_col].fillna(0)
            
            # Train a Random Forest model (robust and interpretable)
            self.demand_model = RandomForestRegressor(
                n_estimators=100,
                max_depth=10,
                random_state=42,
                n_jobs=-1
            )
            
            self.demand_model.fit(X, y)
            self.is_trained = True
            
            logger.info(f"Model trained successfully with {len(feature_cols)} features")
            
        except Exception as e:
            logger.error(f"Error training model: {str(e)}")
            raise
    
    
    def _select_features(self, df: pd.DataFrame) -> List[str]:
        """
        Intelligently select features for modeling.
        We want numerical features that make sense for prediction.
        
        Args:
            df: DataFrame to analyze
            
        Returns:
            List of feature column names
        """
        # Start with numerical columns
        numerical_cols = df.select_dtypes(include=[np.number]).columns.tolist()
        
        # Remove columns we don't want as features
        exclude_cols = ['Order_quantities', 'Revenue_generated', 'Costs']
        features = [col for col in numerical_cols if col not in exclude_cols]
        
        return features
    
    
    def predict_demand(self, df: pd.DataFrame) -> np.ndarray:
        """
        Predict future demand using trained model.
        
        Args:
            df: DataFrame with features
            
        Returns:
            Array of predictions
        """
        if not self.is_trained:
            logger.warning("Model not trained yet. Returning zero predictions.")
            return np.zeros(len(df))
        
        feature_cols = self._select_features(df)
        X = df[feature_cols].fillna(0)
        
        predictions = self.demand_model.predict(X)
        return predictions
    
    
    def get_inventory_recommendations(
        self, 
        df: pd.DataFrame,
        product_filter: Optional[str] = None
    ) -> pd.DataFrame:
        """
        Generate comprehensive inventory management recommendations.
        This is where we tell users what to do!
        
        Args:
            df: Current inventory data
            product_filter: Optional product type to filter
            
        Returns:
            DataFrame with recommendations
        """
        logger.info("Generating inventory recommendations...")
        
        recommendations = []
        
        # Filter if requested
        data = df.copy()
        if product_filter and 'Product_type' in data.columns:
            data = data[data['Product_type'] == product_filter]
        
        for idx, row in data.iterrows():
            rec = self._generate_single_recommendation(row)
            rec['index'] = idx
            recommendations.append(rec)
        
        rec_df = pd.DataFrame(recommendations)
        
        # Sort by priority (critical items first)
        priority_order = {'Critical': 0, 'High': 1, 'Medium': 2, 'Low': 3}
        rec_df['priority_score'] = rec_df['priority'].map(priority_order)
        rec_df = rec_df.sort_values('priority_score').drop('priority_score', axis=1)
        
        logger.info(f"Generated {len(rec_df)} recommendations")
        
        return rec_df
    
    
    def _generate_single_recommendation(self, row: pd.Series) -> Dict:
        """
        Generate a recommendation for a single product/SKU.
        
        Args:
            row: DataFrame row with product data
            
        Returns:
            Dictionary with recommendation details
        """
        # Extract key metrics
        current_stock = row.get('Stock_levels', 0)
        avg_demand = row.get('Order_quantities', 0)
        lead_time = row.get('Lead_times', 7)
        
        # Generate reorder recommendation
        reorder_info = generate_reorder_recommendation(
            current_stock=current_stock,
            avg_demand=avg_demand,
            lead_time=lead_time
        )
        
        # Determine priority
        priority = self._calculate_priority(
            current_stock=current_stock,
            reorder_point=reorder_info['reorder_point'],
            days_until_stockout=reorder_info['days_until_stockout']
        )
        
        # Generate action items
        actions = self._generate_actions(row, reorder_info, priority)
        
        recommendation = {
            'product_type': row.get('Product_type', 'Unknown'),
            'sku': row.get('SKU', 'N/A'),
            'current_stock': current_stock,
            'reorder_point': reorder_info['reorder_point'],
            'recommended_order_qty': reorder_info['recommended_order_qty'],
            'days_until_stockout': reorder_info['days_until_stockout'],
            'priority': priority,
            'action': actions,
            'estimated_cost': self._estimate_order_cost(row, reorder_info['recommended_order_qty'])
        }
        
        return recommendation
    
    
    def _calculate_priority(
        self,
        current_stock: float,
        reorder_point: float,
        days_until_stockout: float
    ) -> str:
        """
        Calculate the urgency/priority of a recommendation.
        
        Args:
            current_stock: Current inventory level
            reorder_point: Calculated reorder point
            days_until_stockout: Days until we run out
            
        Returns:
            Priority level as string
        """
        stock_ratio = safe_divide(current_stock, reorder_point, default=999)
        
        if days_until_stockout < 3 or stock_ratio < 0.3:
            return 'Critical'
        elif days_until_stockout < 7 or stock_ratio < 0.6:
            return 'High'
        elif stock_ratio < 1.0:
            return 'Medium'
        else:
            return 'Low'
    
    
    def _generate_actions(
        self,
        row: pd.Series,
        reorder_info: Dict,
        priority: str
    ) -> str:
        """
        Generate human-readable action items.
        
        Args:
            row: Product data
            reorder_info: Reorder calculations
            priority: Priority level
            
        Returns:
            Action string
        """
        if priority == 'Critical':
            return f"🚨 URGENT: Order {reorder_info['recommended_order_qty']:.0f} units immediately (expedite shipping)"
        elif priority == 'High':
            return f"⚠️ Order {reorder_info['recommended_order_qty']:.0f} units within 2-3 days"
        elif priority == 'Medium':
            return f"📦 Plan to order {reorder_info['recommended_order_qty']:.0f} units this week"
        else:
            return f"✅ Stock levels healthy - review in {reorder_info['days_until_stockout']:.0f} days"
    
    
    def _estimate_order_cost(self, row: pd.Series, quantity: float) -> float:
        """
        Estimate the cost of placing an order.
        
        Args:
            row: Product data
            quantity: Order quantity
            
        Returns:
            Estimated cost
        """
        # Use cost data if available, otherwise estimate
        unit_cost = row.get('Costs', 0) / (row.get('Order_quantities', 1) or 1)
        return round(unit_cost * quantity, 2)
    
    
    def get_supplier_recommendations(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Recommend best suppliers based on performance metrics.
        
        Args:
            df: Supplier performance data
            
        Returns:
            DataFrame with supplier scores and recommendations
        """
        logger.info("Analyzing supplier performance...")
        
        if 'Supplier_name' not in df.columns:
            logger.warning("No supplier data found")
            return pd.DataFrame()
        
        supplier_metrics = []
        
        for supplier in df['Supplier_name'].unique():
            supplier_data = df[df['Supplier_name'] == supplier]
            
            metrics = {
                'supplier_name': supplier,
                'avg_defect_rate': supplier_data['Defect_rates'].mean() if 'Defect_rates' in supplier_data else 0,
                'avg_lead_time': supplier_data['Lead_times'].mean() if 'Lead_times' in supplier_data else 0,
                'total_orders': len(supplier_data),
                'avg_cost': supplier_data['Costs'].mean() if 'Costs' in supplier_data else 0,
            }
            
            # Calculate composite score
            metrics['performance_score'] = calculate_supplier_score(
                defect_rate=metrics['avg_defect_rate'],
                lead_time=metrics['avg_lead_time'],
                cost=metrics['avg_cost'] / 1000  # Normalize cost
            )
            
            # Generate recommendation
            if metrics['performance_score'] < 30:
                metrics['recommendation'] = '⭐ Preferred Supplier - Excellent performance'
            elif metrics['performance_score'] < 50:
                metrics['recommendation'] = '✅ Good Supplier - Reliable performance'
            elif metrics['performance_score'] < 70:
                metrics['recommendation'] = '⚠️ Monitor - Performance needs improvement'
            else:
                metrics['recommendation'] = '❌ Consider Alternatives - Poor performance'
            
            supplier_metrics.append(metrics)
        
        result_df = pd.DataFrame(supplier_metrics)
        result_df = result_df.sort_values('performance_score')
        
        logger.info(f"Analyzed {len(result_df)} suppliers")
        
        return result_df
    
    
    def get_route_optimization_recommendations(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Suggest route optimizations based on shipping modes and costs.
        
        Args:
            df: Shipping and route data
            
        Returns:
            DataFrame with route recommendations
        """
        logger.info("Analyzing shipping routes...")
        
        if 'Transportation_modes' not in df.columns or 'Routes' not in df.columns:
            logger.warning("Missing transportation or route data")
            return pd.DataFrame()
        
        route_analysis = df.groupby(['Routes', 'Transportation_modes']).agg({
            'Shipping_costs': ['mean', 'std', 'count'],
            'Lead_times': 'mean',
            'Costs': 'sum'
        }).reset_index()
        
        route_analysis.columns = ['route', 'mode', 'avg_shipping_cost', 
                                   'shipping_cost_std', 'shipment_count', 
                                   'avg_lead_time', 'total_cost']
        
        # Calculate efficiency score (lower is better)
        route_analysis['efficiency_score'] = (
            route_analysis['avg_shipping_cost'] * 0.4 +
            route_analysis['avg_lead_time'] * 0.3 +
            route_analysis['shipping_cost_std'] * 0.3
        )
        
        # Add recommendations
        route_analysis['recommendation'] = route_analysis['efficiency_score'].apply(
            lambda x: '🚀 Optimal Route' if x < route_analysis['efficiency_score'].quantile(0.33)
            else '✅ Good Route' if x < route_analysis['efficiency_score'].quantile(0.66)
            else '⚠️ Consider Alternatives'
        )
        
        result_df = route_analysis.sort_values('efficiency_score')
        
        logger.info(f"Analyzed {len(result_df)} routes")
        
        return result_df
    
    
    def generate_executive_summary(self, df: pd.DataFrame) -> Dict:
        """
        Create a high-level executive summary of the supply chain status.
        Perfect for dashboards and reports!
        
        Args:
            df: Complete supply chain data
            
        Returns:
            Dictionary with summary metrics
        """
        logger.info("Generating executive summary...")
        
        # Initialize summary with safe defaults
        summary = {
            'total_products': len(df),
            'total_revenue': 0,
            'total_costs': 0,
            'profit_margin': 0,
            'critical_items': 0,
            'avg_stock_level': 0,
            'stockout_risk_high': 0,
            'top_supplier': 'N/A',
            'avg_lead_time': 0,
            'avg_defect_rate': 0,
            'timestamp': datetime.now().strftime('%Y-%m-%d %H:%M:%S')
        }
        
        # Safely calculate revenue
        if 'revenue_generated' in df.columns:
            summary['total_revenue'] = df['revenue_generated'].sum()
        elif 'Revenue_generated' in df.columns:
            summary['total_revenue'] = df['Revenue_generated'].sum()
        
        # Safely calculate costs
        if 'costs' in df.columns:
            summary['total_costs'] = df['costs'].sum()
        elif 'Costs' in df.columns:
            summary['total_costs'] = df['Costs'].sum()
        
        # Calculate profit margin
        if summary['total_revenue'] > 0:
            summary['profit_margin'] = (
                (summary['total_revenue'] - summary['total_costs']) / 
                summary['total_revenue'] * 100
            )
        
        # Safely get stock levels
        if 'stock_levels' in df.columns:
            summary['avg_stock_level'] = df['stock_levels'].mean()
        elif 'Stock_levels' in df.columns:
            summary['avg_stock_level'] = df['Stock_levels'].mean()
        
        # Count critical items (handle both column name cases)
        stock_col = None
        order_col = None
        
        if 'stock_levels' in df.columns:
            stock_col = 'stock_levels'
        elif 'Stock_levels' in df.columns:
            stock_col = 'Stock_levels'
            
        if 'order_quantities' in df.columns:
            order_col = 'order_quantities'
        elif 'Order_quantities' in df.columns:
            order_col = 'Order_quantities'
        
        if stock_col and order_col:
            temp_ratio = df[stock_col] / (df[order_col] + 1)
            summary['critical_items'] = (temp_ratio < CRITICAL_STOCK_THRESHOLD).sum()
            summary['stockout_risk_high'] = (temp_ratio < 0.5).sum()
        
        # Safely get lead time
        if 'lead_times' in df.columns:
            summary['avg_lead_time'] = df['lead_times'].mean()
        elif 'Lead_times' in df.columns:
            summary['avg_lead_time'] = df['Lead_times'].mean()
        
        # Safely get defect rate
        if 'defect_rates' in df.columns:
            summary['avg_defect_rate'] = df['defect_rates'].mean()
        elif 'Defect_rates' in df.columns:
            summary['avg_defect_rate'] = df['Defect_rates'].mean()
        
        # Find top supplier (handle both column name cases)
        supplier_col = None
        if 'supplier_name' in df.columns:
            supplier_col = 'supplier_name'
        elif 'Supplier_name' in df.columns:
            supplier_col = 'Supplier_name'
        
        if supplier_col and order_col:
            try:
                top_supplier_data = df.groupby(supplier_col)[order_col].sum()
                if len(top_supplier_data) > 0:
                    summary['top_supplier'] = top_supplier_data.idxmax()
            except Exception as e:
                logger.warning(f"Could not determine top supplier: {str(e)}")
                summary['top_supplier'] = 'N/A'
        
        return summary
    
    
    def save_model(self, filepath: str):
        """Save the trained model to disk."""
        if not self.is_trained:
            logger.warning("No trained model to save")
            return
        
        try:
            joblib.dump(self.demand_model, filepath)
            logger.info(f"Model saved to {filepath}")
        except Exception as e:
            logger.error(f"Error saving model: {str(e)}")
    
    
    def load_model(self, filepath: str):
        """Load a trained model from disk."""
        try:
            self.demand_model = joblib.load(filepath)
            self.is_trained = True
            logger.info(f"Model loaded from {filepath}")
        except Exception as e:
            logger.error(f"Error loading model: {str(e)}")