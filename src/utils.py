"""
Utility functions used in the Supply Chain Recommender System
"""

import numpy as np

# Default thresholds
CRITICAL_STOCK_THRESHOLD = 0.3   # stock < 30% of demand
OPTIMAL_STOCK_THRESHOLD = 1.0    # stock >= demand


def safe_divide(a, b, default=0):
    """Safe division to avoid crashing on divide-by-zero"""
    return a / b if b not in [0, None, np.nan] else default


def calculate_stockout_risk(current_stock, avg_demand, lead_time):
    """
    Estimate stockout risk using basic demand * lead time model
    Risk Score Scale:
    0 = No Risk ,  1 = Extreme Risk
    """
    future_consumption = avg_demand * lead_time
    ratio = safe_divide(current_stock, future_consumption, default=1)

    if ratio >= 1: 
        return 0.0  # safe
    elif ratio >= 0.7:
        return 0.3  # low risk
    elif ratio >= 0.4:
        return 0.6  # medium risk
    else:
        return 1.0  # dangerous risk


def generate_reorder_recommendation(current_stock, avg_demand, lead_time):
    """Return reorder point + recommended qty"""
    reorder_point = avg_demand * lead_time
    shortage = max(0, reorder_point - current_stock)

    risk = calculate_stockout_risk(current_stock, avg_demand, lead_time)

    recommended_qty = shortage + (avg_demand * 2 if risk == 1.0 else avg_demand)

    return {
        "reorder_point": round(reorder_point, 2),
        "recommended_order_qty": round(recommended_qty, 2),
        "days_until_stockout": round(safe_divide(current_stock, avg_demand, default=99), 2)
    }


def calculate_supplier_score(defect_rate, lead_time, cost):
    """
    Score supplier on 0-100 scale (lower better)
    Factors:
    - Defects : 50%
    - Lead time : 30%
    - Cost : 20%
    """
    defect_score = defect_rate * 50
    lead_score = lead_time * 30
    cost_score = cost * 20
    return round(defect_score + lead_score + cost_score, 2)
