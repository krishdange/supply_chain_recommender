"""
Unit tests for the Supply Chain Recommender System.
Testing is caring - let's make sure everything works!
"""

import pytest
import pandas as pd
import numpy as np
from pathlib import Path
import sys

# Add src to path
sys.path.append(str(Path(__file__).parent.parent))

from src.recommender import SupplyChainRecommender
from src.utils import (
    calculate_stockout_risk,
    generate_reorder_recommendation,
    calculate_supplier_score,
    safe_divide,
    detect_outliers_iqr
)


@pytest.fixture
def sample_dataframe():
    """Create a sample dataframe for testing."""
    np.random.seed(42)
    
    data = {
        'Product_type': ['Electronics', 'Clothing', 'Food', 'Electronics', 'Clothing'],
        'SKU': ['SKU001', 'SKU002', 'SKU003', 'SKU004', 'SKU005'],
        'Price': np.random.uniform(10, 100, 5),
        'Availability': np.random.randint(0, 100, 5),
        'Number_of_products_sold': np.random.randint(10, 500, 5),
        'Revenue_generated': np.random.uniform(1000, 10000, 5),
        'Stock_levels': np.random.randint(50, 500, 5),
        'Lead_times': np.random.randint(3, 20, 5),
        'Order_quantities': np.random.randint(100, 1000, 5),
        'Shipping_times': np.random.randint(1, 10, 5),
        'Shipping_carriers': ['Carrier A', 'Carrier B', 'Carrier A', 'Carrier C', 'Carrier B'],
        'Shipping_costs': np.random.uniform(5, 50, 5),
        'Supplier_name': ['Supplier 1', 'Supplier 2', 'Supplier 1', 'Supplier 3', 'Supplier 2'],
        'Location': ['Location A', 'Location B', 'Location A', 'Location C', 'Location B'],
        'Lead_time': np.random.randint(5, 15, 5),
        'Production_volumes': np.random.randint(100, 1000, 5),
        'Manufacturing_lead_time': np.random.randint(3, 15, 5),
        'Manufacturing_costs': np.random.uniform(100, 1000, 5),
        'Inspection_results': ['Pass', 'Pass', 'Fail', 'Pass', 'Pass'],
        'Defect_rates': np.random.uniform(0, 10, 5),
        'Transportation_modes': ['Air', 'Sea', 'Road', 'Air', 'Sea'],
        'Routes': ['Route A', 'Route B', 'Route A', 'Route C', 'Route B'],
        'Costs': np.random.uniform(100, 1000, 5)
    }
    
    return pd.DataFrame(data)


@pytest.fixture
def recommender():
    """Create a recommender instance for testing."""
    return SupplyChainRecommender()


class TestUtilityFunctions:
    """Test suite for utility functions."""
    
    def test_safe_divide_normal(self):
        """Test safe_divide with normal inputs."""
        result = safe_divide(10, 2)
        assert result == 5.0
    
    def test_safe_divide_by_zero(self):
        """Test safe_divide handles division by zero."""
        result = safe_divide(10, 0, default=0.0)
        assert result == 0.0
    
    def test_safe_divide_custom_default(self):
        """Test safe_divide with custom default."""
        result = safe_divide(10, 0, default=999.0)
        assert result == 999.0
    
    def test_calculate_stockout_risk(self):
        """Test stockout risk calculation."""
        row = pd.Series({
            'Stock_levels': 50,
            'Order_quantities': 100
        })
        
        risk = calculate_stockout_risk(row)
        assert risk in ['High', 'Medium', 'Low', 'Unknown']
    
    def test_calculate_stockout_risk_high(self):
        """Test high stockout risk detection."""
        row = pd.Series({
            'Stock_levels': 10,
            'Order_quantities': 100
        })
        
        risk = calculate_stockout_risk(row)
        assert risk == 'High'
    
    def test_calculate_stockout_risk_low(self):
        """Test low stockout risk detection."""
        row = pd.Series({
            'Stock_levels': 500,
            'Order_quantities': 100
        })
        
        risk = calculate_stockout_risk(row)
        assert risk == 'Low'
    
    def test_generate_reorder_recommendation(self):
        """Test reorder recommendation generation."""
        result = generate_reorder_recommendation(
            current_stock=100,
            avg_demand=20,
            lead_time=7,
            safety_stock_factor=1.5
        )
        
        assert 'reorder_point' in result
        assert 'recommended_order_qty' in result
        assert 'safety_stock' in result
        assert 'should_reorder_now' in result
        assert 'days_until_stockout' in result
        
        # Check calculations
        assert result['safety_stock'] == 30  # 20 * 1.5
        assert result['reorder_point'] == 170  # (20 * 7) + 30
    
    def test_calculate_supplier_score(self):
        """Test supplier scoring function."""
        score = calculate_supplier_score(
            defect_rate=5.0,
            lead_time=10,
            cost=50
        )
        
        assert isinstance(score, float)
        assert 0 <= score <= 100
    
    def test_detect_outliers_iqr(self, sample_dataframe):
        """Test outlier detection."""
        outliers = detect_outliers_iqr(sample_dataframe, 'Stock_levels')
        
        assert isinstance(outliers, pd.Series)
        assert outliers.dtype == bool


class TestSupplyChainRecommender:
    """Test suite for the main recommender class."""
    
    def test_recommender_initialization(self, recommender):
        """Test recommender initializes correctly."""
        assert recommender is not None
        assert not recommender.is_trained
        assert recommender.thresholds is not None
    
    def test_recommender_with_custom_config(self):
        """Test recommender with custom configuration."""
        config = {
            'critical_stock': 0.3,
            'optimal_stock': 2.0
        }
        rec = SupplyChainRecommender(config=config)
        
        assert rec.thresholds['critical_stock'] == 0.3
        assert rec.thresholds['optimal_stock'] == 2.0
    
    def test_fit_model(self, recommender, sample_dataframe):
        """Test model training."""
        recommender.fit(sample_dataframe)
        
        assert recommender.is_trained
        assert recommender.demand_model is not None
    
    def test_predict_demand_untrained(self, recommender, sample_dataframe):
        """Test prediction without training."""
        predictions = recommender.predict_demand(sample_dataframe)
        
        # Should return zeros when untrained
        assert len(predictions) == len(sample_dataframe)
        assert all(predictions == 0)
    
    def test_predict_demand_trained(self, recommender, sample_dataframe):
        """Test prediction after training."""
        recommender.fit(sample_dataframe)
        predictions = recommender.predict_demand(sample_dataframe)
        
        assert len(predictions) == len(sample_dataframe)
        assert not all(predictions == 0)
    
    def test_get_inventory_recommendations(self, recommender, sample_dataframe):
        """Test inventory recommendations generation."""
        recommendations = recommender.get_inventory_recommendations(sample_dataframe)
        
        assert isinstance(recommendations, pd.DataFrame)
        assert len(recommendations) > 0
        
        # Check required columns
        required_cols = ['product_type', 'current_stock', 'reorder_point', 
                        'recommended_order_qty', 'priority', 'action']
        for col in required_cols:
            assert col in recommendations.columns
    
    def test_get_inventory_recommendations_with_filter(self, recommender, sample_dataframe):
        """Test filtered inventory recommendations."""
        recommendations = recommender.get_inventory_recommendations(
            sample_dataframe, 
            product_filter='Electronics'
        )
        
        assert len(recommendations) > 0
        # All recommendations should be for Electronics
        assert all(recommendations['product_type'] == 'Electronics')
    
    def test_calculate_priority_critical(self, recommender):
        """Test critical priority calculation."""
        priority = recommender._calculate_priority(
            current_stock=10,
            reorder_point=100,
            days_until_stockout=2
        )
        
        assert priority == 'Critical'
    
    def test_calculate_priority_low(self, recommender):
        """Test low priority calculation."""
        priority = recommender._calculate_priority(
            current_stock=200,
            reorder_point=100,
            days_until_stockout=20
        )
        
        assert priority == 'Low'
    
    def test_get_supplier_recommendations(self, recommender, sample_dataframe):
        """Test supplier recommendations."""
        supplier_recs = recommender.get_supplier_recommendations(sample_dataframe)
        
        assert isinstance(supplier_recs, pd.DataFrame)
        assert len(supplier_recs) > 0
        
        # Check required columns
        required_cols = ['supplier_name', 'performance_score', 'recommendation']
        for col in required_cols:
            assert col in supplier_recs.columns
    
    def test_get_route_optimization_recommendations(self, recommender, sample_dataframe):
        """Test route optimization recommendations."""
        route_recs = recommender.get_route_optimization_recommendations(sample_dataframe)
        
        assert isinstance(route_recs, pd.DataFrame)
        
        if len(route_recs) > 0:
            assert 'route' in route_recs.columns
            assert 'efficiency_score' in route_recs.columns
    
    def test_generate_executive_summary(self, recommender, sample_dataframe):
        """Test executive summary generation."""
        summary = recommender.generate_executive_summary(sample_dataframe)
        
        assert isinstance(summary, dict)
        
        # Check required keys
        required_keys = ['total_products', 'total_revenue', 'total_costs', 
                        'profit_margin', 'avg_lead_time']
        for key in required_keys:
            assert key in summary
    
    def test_generate_single_recommendation(self, recommender):
        """Test single product recommendation."""
        row = pd.Series({
            'Product_type': 'Electronics',
            'SKU': 'SKU001',
            'Stock_levels': 50,
            'Order_quantities': 100,
            'Lead_times': 7,
            'Costs': 500
        })
        
        rec = recommender._generate_single_recommendation(row)
        
        assert isinstance(rec, dict)
        assert 'priority' in rec
        assert 'action' in rec
        assert 'current_stock' in rec
    
    def test_estimate_order_cost(self, recommender):
        """Test order cost estimation."""
        row = pd.Series({
            'Costs': 1000,
            'Order_quantities': 100
        })
        
        cost = recommender._estimate_order_cost(row, quantity=50)
        
        assert isinstance(cost, float)
        assert cost > 0


class TestEdgeCases:
    """Test edge cases and error handling."""
    
    def test_empty_dataframe(self, recommender):
        """Test handling of empty dataframe."""
        empty_df = pd.DataFrame()
        
        # Should not raise an error
        recommendations = recommender.get_inventory_recommendations(empty_df)
        assert len(recommendations) == 0
    
    def test_missing_columns(self, recommender):
        """Test handling of missing columns."""
        incomplete_df = pd.DataFrame({
            'Product_type': ['A', 'B'],
            'Stock_levels': [10, 20]
        })
        
        # Should handle gracefully
        recommendations = recommender.get_inventory_recommendations(incomplete_df)
        assert isinstance(recommendations, pd.DataFrame)
    
    def test_nan_values(self, recommender):
        """Test handling of NaN values."""
        df_with_nan = pd.DataFrame({
            'Product_type': ['A', 'B', 'C'],
            'Stock_levels': [10, np.nan, 30],
            'Order_quantities': [100, 200, np.nan],
            'Lead_times': [7, 14, 7]
        })
        
        recommendations = recommender.get_inventory_recommendations(df_with_nan)
        assert len(recommendations) == 3
    
    def test_zero_values(self, recommender):
        """Test handling of zero values."""
        row = pd.Series({
            'Product_type': 'Test',
            'SKU': 'TEST001',
            'Stock_levels': 0,
            'Order_quantities': 0,
            'Lead_times': 0
        })
        
        rec = recommender._generate_single_recommendation(row)
        assert rec is not None
        assert 'priority' in rec


class TestIntegration:
    """Integration tests for complete workflows."""
    
    def test_complete_workflow(self, recommender, sample_dataframe):
        """Test a complete analysis workflow."""
        # 1. Get inventory recommendations
        inventory_recs = recommender.get_inventory_recommendations(sample_dataframe)
        assert len(inventory_recs) > 0
        
        # 2. Get supplier recommendations
        supplier_recs = recommender.get_supplier_recommendations(sample_dataframe)
        assert len(supplier_recs) > 0
        
        # 3. Get executive summary
        summary = recommender.generate_executive_summary(sample_dataframe)
        assert summary['total_products'] == len(sample_dataframe)
    
    def test_train_and_predict_workflow(self, recommender, sample_dataframe):
        """Test model training and prediction workflow."""
        # Train model
        recommender.fit(sample_dataframe)
        assert recommender.is_trained
        
        # Make predictions
        predictions = recommender.predict_demand(sample_dataframe)
        assert len(predictions) == len(sample_dataframe)
        
        # Generate recommendations using trained model
        recommendations = recommender.get_inventory_recommendations(sample_dataframe)
        assert len(recommendations) > 0


if __name__ == '__main__':
    # Run tests with verbose output
    pytest.main([__file__, '-v', '--tb=short'])