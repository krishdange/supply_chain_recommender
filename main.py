"""
Main CLI script for running the Supply Chain Recommender.
This is your command-line interface to interact with the system.

Usage:
    python main.py --action inventory
    python main.py --action suppliers
    python main.py --action routes
    python main.py --action summary
"""

import argparse
import sys
from pathlib import Path
import pandas as pd
from tabulate import tabulate

# Add src to path so we can import our modules
sys.path.append(str(Path(__file__).parent))

from src.recommender import SupplyChainRecommender
from src.utils import get_data_quality_report


def print_banner():
    banner = """
    ╔══════════════════════════════════════════════════════════╗
    ║   Supply Chain Recommendation System v1.0               ║
    ║   Intelligent recommendations for supply chain optimization ║
    ╚══════════════════════════════════════════════════════════╝
    """
    print(banner)


def inventory_analysis(recommender, df, args):
    print("\n🔍 Analyzing Inventory Levels...\n")

    recommendations = recommender.get_inventory_recommendations(
        df,
        product_filter=args.product if hasattr(args, 'product') else None
    )

    print("=" * 100)
    print("TOP PRIORITY ITEMS")
    print("=" * 100)

    if 'priority' not in recommendations.columns:
        print("❌ Inventory Priority Not Found")
        return

    top_items = recommendations[recommendations['priority'].isin(['Critical', 'High'])].head(10)

    if len(top_items) > 0:
        display_cols = ['product_type', 'stock_levels', 'reorder_point',
                        'recommended_order_qty', 'priority', 'action']
        print(tabulate(top_items[display_cols], headers='keys', tablefmt='grid', showindex=False))
    else:
        print("✅ All inventory levels are healthy!")

    print("\n" + "=" * 100)
    print("INVENTORY SUMMARY")
    print("=" * 100)

    priority_counts = recommendations['priority'].value_counts()
    print(f"\nCritical Items: {priority_counts.get('Critical', 0)}")
    print(f"High Priority Items: {priority_counts.get('High', 0)}")
    print(f"Medium Priority Items: {priority_counts.get('Medium', 0)}")
    print(f"Low Priority Items: {priority_counts.get('Low', 0)}")

    total_reorder_cost = recommendations['estimated_cost'].sum()
    print(f"\nTotal Estimated Reorder Cost: ${total_reorder_cost:,.2f}")

    output_file = 'reports/inventory_recommendations.csv'
    recommendations.to_csv(output_file, index=False)
    print(f"\n💾 Full recommendations saved to: {output_file}")


def supplier_analysis(recommender, df, args):
    print("\n🏭 Analyzing Supplier Performance...\n")

    supplier_recs = recommender.get_supplier_recommendations(df)

    print("=" * 100)
    print("SUPPLIER PERFORMANCE RANKINGS")
    print("=" * 100)

    display_cols = supplier_recs.columns
    print(tabulate(supplier_recs.head(15)[display_cols],
                  headers='keys', tablefmt='grid', showindex=False))

    best_supplier = supplier_recs.iloc[0]
    worst_supplier = supplier_recs.iloc[-1]

    print("\n" + "=" * 100)
    print("KEY INSIGHTS")
    print("=" * 100)

    print(f"\n⭐ Best Performing Supplier: {best_supplier['supplier_name']}")
    print(f"   - Performance Score: {best_supplier['performance_score']:.2f}")

    print(f"\n❌ Needs Improvement: {worst_supplier['supplier_name']}")
    print(f"   - Performance Score: {worst_supplier['performance_score']:.2f}")

    output_file = 'reports/supplier_recommendations.csv'
    supplier_recs.to_csv(output_file, index=False)
    print(f"\n💾 Full analysis saved to: {output_file}")


def route_analysis(recommender, df, args):
    print("\n🚚 Analyzing Shipping Routes...\n")

    route_recs = recommender.get_route_optimization_recommendations(df)

    if len(route_recs) == 0:
        print("⚠ No route data available")
        return

    display_cols = route_recs.columns
    print(tabulate(route_recs.head(15)[display_cols],
                  headers='keys', tablefmt='grid', showindex=False))

    output_file = 'reports/route_recommendations.csv'
    route_recs.to_csv(output_file, index=False)
    print(f"\n💾 Full analysis saved to: {output_file}")


def executive_summary(recommender, df, args):
    print("\n📊 Generating Executive Summary...\n")

    summary = recommender.generate_executive_summary(df)

    print("=" * 100)
    print("EXECUTIVE DASHBOARD")
    print("=" * 100)

    print(f"""
    📦 INVENTORY METRICS
    ────────────────────────────────────
    Total Products:              {summary['total_products']}
    Average Stock Level:         {summary['avg_stock_level']:.0f}
    Critical Items:              {summary['critical_items']}
    High Stockout Risk:          {summary['stockout_risk_high']}

    💰 FINANCIAL METRICS
    ────────────────────────────────────
    Total Revenue:               ${summary['total_revenue']:,.2f}
    Total Costs:                 ${summary['total_costs']:,.2f}
    Profit Margin:               {summary['profit_margin']:.2f}%

    🏭 SUPPLIER METRICS
    ────────────────────────────────────
    Top Supplier:                {summary['top_supplier']}
    Average Lead Time:           {summary['avg_lead_time']:.1f} days
    Average Defect Rate:         {summary['avg_defect_rate']:.2f}%

    📅 Report Generated: {summary['timestamp']}
    """)

    print("\n" + "=" * 100)
    print("TOP RECOMMENDATIONS")
    print("=" * 100)

    if summary['critical_items'] > 0:
        print(f"\n🚨 URGENT: {summary['critical_items']} items need restocking!")

    if summary['profit_margin'] < 10:
        print(f"\n💡 Insight: Profit margins low → Optimize costs!")


def train_model(recommender, df, args):
    print("\n🤖 Training Demand Forecasting Model...\n")

    recommender.fit(df)

    if recommender.is_trained:
        print("✅ Model trained successfully!")

        model_path = 'models/demand_forecast.pkl'
        recommender.save_model(model_path)
        print(f"💾 Model saved: {model_path}")

        predictions = recommender.predict_demand(df.head(5))
        print("\nSample Predictions:")
        for i, pred in enumerate(predictions, 1):
            print(f"  Item {i}: {pred:.2f}")
    else:
        print("❌ Model training failed.")


def data_quality_check(df):
    print("\n🔍 Running Data Quality Checks...\n")
    report = get_data_quality_report(df)

    print("=" * 100)
    print("DATA QUALITY REPORT")
    print("=" * 100)

    print(f"\nDataset Shape: {report['total_rows']} rows × {report['total_columns']} columns")
    print(f"Memory Usage: {report['memory_usage_mb']:.2f} MB")
    print(f"Duplicate Rows: {report['duplicate_rows']}")


def main():
    print_banner()

    parser = argparse.ArgumentParser()
    parser.add_argument('--action', type=str, required=True,
                        choices=['inventory', 'suppliers', 'routes', 'summary', 'train', 'quality'])
    parser.add_argument('--data', type=str, default='data/supply_chain_data.csv')
    parser.add_argument('--product', type=str)
    args = parser.parse_args()

    try:
        recommender = SupplyChainRecommender(args.data)
        df = recommender.df.copy()
        print(f"\n📂 Dataset loaded successfully!")
        print(f"➡ Rows: {len(df)}, Columns: {len(df.columns)}\n")
    except:
        print("❌ Failed loading dataset")
        sys.exit(1)

    actions = {
        'inventory': inventory_analysis,
        'suppliers': supplier_analysis,
        'routes': route_analysis,
        'summary': executive_summary,
        'train': train_model,
        'quality': lambda r, d, a: data_quality_check(d)
    }

    actions[args.action](recommender, df, args)
    print("\n✅ Analysis complete!\n")


if __name__ == '__main__':
    main()
