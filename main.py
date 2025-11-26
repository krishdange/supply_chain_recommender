import argparse
import sys
from pathlib import Path
from tabulate import tabulate
from src.recommender import SupplyChainRecommender


def print_banner():
    print("""
    ╔════════════════════════════════════════════════════╗
    ║   Supply Chain Recommendation System v1.0         ║
    ║   AI-based Supply Chain Optimization Engine       ║
    ╚════════════════════════════════════════════════════╝
    """)


def main():
    print_banner()

    parser = argparse.ArgumentParser()
    parser.add_argument("--action", required=True,
                        choices=["inventory", "suppliers", "routes", "summary", "train"])
    parser.add_argument("--data", default="data/supply_chain_data.csv")
    args = parser.parse_args()

    recommender = SupplyChainRecommender(args.data)
    df = recommender.df.copy()

    if df.empty:
        print("❌ Failed loading dataset"); return

    if args.action == "inventory":
        res = recommender.get_inventory_recommendations(df)
        print(tabulate(res.head(10), headers="keys", tablefmt="fancy_grid"))

    elif args.action == "suppliers":
        res = recommender.get_supplier_recommendations(df)
        print(tabulate(res, headers="keys", tablefmt="fancy_grid"))

    elif args.action == "routes":
        res = recommender.get_route_optimization_recommendations(df)
        print(tabulate(res.head(10), headers="keys", tablefmt="fancy_grid"))

    elif args.action == "summary":
        res = recommender.generate_executive_summary(df)
        for k, v in res.items(): print(f"{k}: {v}")

    elif args.action == "train":
        recommender.fit(df)
        print("✅ Model Trained Successfully!")


if __name__ == "__main__":
    main()
