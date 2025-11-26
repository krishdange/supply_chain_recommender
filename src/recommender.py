import pandas as pd
import numpy as np
from datetime import datetime
from sklearn.linear_model import LinearRegression
from .utils import (
    calculate_stockout_risk,
    generate_reorder_recommendation,
    calculate_supplier_score
)

class SupplyChainRecommender:

    def __init__(self, data_path):
        self.df = pd.read_csv(data_path)
        self.is_trained = False
        self.model = None

        # Normalize column names automatically
        self.df.columns = (
            self.df.columns
            .str.lower()
            .str.replace(" ", "_")
            .str.replace("-", "_")
        )

    # ---------------- INVENTORY RECOMMENDATIONS ---------------- #
    def get_inventory_recommendations(self, df, product_filter=None):

        data = df.copy()

        if product_filter:
            data = data[data['product_type'].str.contains(product_filter, case=False)]

        # rename usability
        stock_col = "stock_levels"
        avail_col = "availability"
        lead_col = "lead_time"

        data["avg_demand"] = data["number_of_products_sold"] / 30

        rec_results = data.apply(lambda row: generate_reorder_recommendation(
            current_stock=row[stock_col],
            avg_demand=row["avg_demand"],
            lead_time=row[lead_col],
        ), axis=1, result_type="expand")

        data = pd.concat([data, rec_results], axis=1)

        # Priority label
        data["priority"] = data["reorder_point"] - data[stock_col]
        data["priority"] = np.where(data["priority"] > 20, "Critical",
                             np.where(data["priority"] > 10, "High",
                             np.where(data["priority"] > 5, "Medium", "Low")))

        data["action"] = data["priority"].apply(
            lambda x: "Order 9 units urgently" if x == "Critical" else
                      "Schedule purchase" if x == "High" else
                      "Monitor weekly"
        )

        # estimated reorder cost
        data["estimated_cost"] = data["recommended_order_qty"] * data["price"]

        return data

    # ---------------- SUPPLIER RECOMMENDATIONS ---------------- #
    def get_supplier_recommendations(self, df):

        data = df.copy()
        score_list = []

        for _, row in data.iterrows():
            score = calculate_supplier_score(
                row["defect_rates"],
                row["lead_time"],
                row["price"]
            )
            score_list.append(score)

        data["performance_score"] = score_list
        data = data.sort_values("performance_score").reset_index(drop=True)

        return data[["supplier_name", "location", "lead_time",
                     "defect_rates", "performance_score"]]

    # ---------------- ROUTE OPTIMIZATION ---------------- #
    def get_route_optimization_recommendations(self, df):

        if "routes" not in df.columns or "transportation_modes" not in df.columns:
            return pd.DataFrame()

        grp = df.groupby(["routes", "transportation_modes"]).agg({
            "shipping_costs": "mean",
            "lead_time": "mean",
            "costs": "sum"
        }).reset_index()

        grp["route_score"] = grp["shipping_costs"] + grp["lead_time"]
        grp = grp.sort_values("route_score")

        return grp[["routes", "transportation_modes",
                    "shipping_costs", "lead_time", "costs", "route_score"]]

    # ---------------- EXECUTIVE SUMMARY ---------------- #
    def generate_executive_summary(self, df):

        summary = {
            "total_products": len(df),
            "avg_stock_level": df["stock_levels"].mean(),
            "critical_items": (df["stock_levels"] < 10).sum(),
            "stockout_risk_high": (df["stock_levels"] <= 5).sum(),
            "total_revenue": df["revenue_generated"].sum(),
            "total_costs": df["costs"].sum(),
            "profit_margin": round(
                (df["revenue_generated"].sum() - df["costs"].sum())
                / df["revenue_generated"].sum() * 100, 2
            ),
            "top_supplier": df.groupby("supplier_name")["number_of_products_sold"]
                                .sum().idxmax(),
            "avg_lead_time": df["lead_time"].mean(),
            "avg_defect_rate": df["defect_rates"].mean(),
            "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        }
        return summary

    # ---------------- ML MODEL (OPTIONAL) ---------------- #
    def fit(self, df):

        X = df[["availability", "lead_time"]]
        y = df["number_of_products_sold"]

        self.model = LinearRegression()
        self.model.fit(X, y)
        self.is_trained = True

    def predict_demand(self, df):

        if not self.is_trained:
            return np.zeros(len(df))

        X_pred = df[["availability", "lead_time"]]
        return self.model.predict(X_pred)

    def save_model(self, path):
        import pickle
        with open(path, "wb") as f:
            pickle.dump(self.model, f)
