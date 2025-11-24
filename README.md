# 📦 Supply Chain Recommendation System

An intelligent, end-to-end supply chain optimization system that provides data-driven recommendations for inventory management, supplier selection, and route optimization.

![Python](https://img.shields.io/badge/Python-3.8+-blue.svg)
![License](https://img.shields.io/badge/License-MIT-green.svg)
![Status](https://img.shields.io/badge/Status-Production-brightgreen.svg)

## 🎯 Project Overview

This project demonstrates a comprehensive supply chain analytics solution that combines data science, machine learning, and interactive visualization to optimize supply chain operations. Built as a portfolio project, it showcases skills in:

- **Data Analysis & ETL**: Cleaning, transforming, and analyzing complex supply chain datasets
- **Machine Learning**: Demand forecasting using ensemble methods
- **Recommendation Systems**: Intelligent algorithms for inventory and supplier optimization
- **Interactive Dashboards**: Real-time insights via Streamlit and Power BI
- **Software Engineering**: Production-ready code with testing, documentation, and best practices

## ✨ Key Features

### 1. **Intelligent Inventory Management**
- Automatic reorder point calculations
- Safety stock optimization
- Stockout risk prediction
- Priority-based action recommendations

### 2. **Supplier Performance Analysis**
- Multi-dimensional supplier scoring
- Defect rate monitoring
- Lead time analysis
- Supplier recommendations

### 3. **Route Optimization**
- Cost-efficiency analysis
- Transportation mode comparison
- Route performance metrics

### 4. **Demand Forecasting**
- Machine learning-based predictions
- Seasonal pattern detection
- Historical trend analysis

### 5. **Interactive Dashboard**
- Real-time metrics and KPIs
- Visual analytics with Plotly
- Customizable thresholds
- Export functionality

## 🏗️ Project Structure

```
supply_chain_recommender/
│
├── data/                          # Data directory
│   └── supply_chain_data.csv     # Dataset (not included in repo)
│
├── src/                           # Source code
│   ├── __init__.py               # Package initialization
│   ├── recommender.py            # Main recommendation engine
│   └── utils.py                  # Helper functions
│
├── notebooks/                     # Jupyter notebooks
│   ├── 01_data_cleaning.ipynb
│   ├── 02_feature_engineering.ipynb
│   ├── 03_recommender_dev.ipynb
│   └── 04_visualization.ipynb
│
├── app/                          # Streamlit application
│   └── streamlit_app.py         # Interactive dashboard
│
├── dashboard/                    # Power BI files
│   └── power_bi_dashboard.pbix
│
├── models/                       # Saved models
│   ├── demand_forecast.pkl
│   └── scaling.pkl
│
├── reports/                      # Generated reports
│   ├── project_summary.pdf
│   └── feature_importance.png
│
├── tests/                        # Unit tests
│   └── test_recommender.py
│
├── main.py                       # CLI interface
├── requirements.txt              # Dependencies
├── .gitignore                   # Git ignore rules
└── README.md                    # Documentation
```

## 🚀 Getting Started

### Prerequisites

- Python 3.8 or higher
- pip package manager
- (Optional) Power BI Desktop for dashboard

### Installation

1. **Clone the repository**
```bash
git clone https://github.com/yourusername/supply_chain_recommender.git
cd supply_chain_recommender
```

2. **Create virtual environment**
```bash
python -m venv venv

# On Windows
venv\Scripts\activate

# On macOS/Linux
source venv/bin/activate
```

3. **Install dependencies**
```bash
pip install -r requirements.txt
```

4. **Add your dataset**
   - Download supply chain dataset from [Kaggle](https://www.kaggle.com/datasets/harshsingh2209/supply-chain-analysis)
   - Place `supply_chain_data.csv` in the `data/` directory

### Quick Start

#### Using the CLI

```bash
# Get inventory recommendations
python main.py --action inventory

# Analyze supplier performance
python main.py --action suppliers

# View executive summary
python main.py --action summary

# Check data quality
python main.py --action quality

# Train forecasting model
python main.py --action train
```

#### Using the Dashboard

```bash
streamlit run app/streamlit_app.py
```

Then navigate to `http://localhost:8501` in your browser.

## 📊 Usage Examples

### Python API

```python
from src import SupplyChainRecommender, load_data

# Load data
df = load_data('data/supply_chain_data.csv')

# Initialize recommender
recommender = SupplyChainRecommender()

# Get inventory recommendations
inventory_recs = recommender.get_inventory_recommendations(df)
print(inventory_recs.head())

# Analyze suppliers
supplier_recs = recommender.get_supplier_recommendations(df)
print(supplier_recs.head())

# Generate executive summary
summary = recommender.generate_executive_summary(df)
print(summary)
```

### Training a Forecasting Model

```python
# Train demand forecasting model
recommender.fit(df, target_col='Order_quantities')

# Make predictions
predictions = recommender.predict_demand(df)

# Save model
recommender.save_model('models/demand_forecast.pkl')
```

## 🧪 Testing

Run the test suite:

```bash
# Run all tests
pytest tests/ -v

# Run with coverage
pytest tests/ --cov=src --cov-report=html

# Run specific test file
pytest tests/test_recommender.py -v
```

## 📈 Key Algorithms & Techniques

### 1. Inventory Optimization
- **Reorder Point Formula**: `ROP = (Avg Demand × Lead Time) + Safety Stock`
- **Safety Stock**: Based on demand variability and service level
- **Economic Order Quantity (EOQ)**: Optimizes order sizes

### 2. Supplier Scoring
Multi-criteria scoring based on:
- Quality (defect rate) - 40% weight
- Lead time - 30% weight
- Cost - 30% weight

### 3. Demand Forecasting
- Random Forest Regressor for non-linear patterns
- Feature engineering (seasonality, trends, lag features)
- Cross-validation for robust predictions

### 4. Route Optimization
- Efficiency scoring based on cost, time, and reliability
- Pareto analysis for trade-offs
- Transportation mode comparison

## 📊 Sample Insights

From the analysis, this system can identify:

- **Critical Stock Items**: Products requiring immediate reordering
- **Top Performing Suppliers**: Based on quality, delivery, and cost
- **Optimal Routes**: Most cost-effective shipping paths
- **Demand Patterns**: Seasonal trends and forecasts
- **Cost Savings Opportunities**: Inefficiencies in current operations

## 🔍 Data Schema

Expected columns in input dataset:

| Column | Type | Description |
|--------|------|-------------|
| Product_type | String | Category of product |
| SKU | String | Stock keeping unit identifier |
| Price | Float | Product price |
| Stock_levels | Integer | Current inventory level |
| Order_quantities | Integer | Order size |
| Lead_times | Integer | Supplier lead time (days) |
| Supplier_name | String | Supplier identifier |
| Defect_rates | Float | Percentage defective |
| Shipping_costs | Float | Cost to ship |
| Routes | String | Shipping route |
| Transportation_modes | String | Mode of transport |

## 🎨 Dashboard Features

The Streamlit dashboard includes:

1. **Executive Dashboard** - High-level KPIs and alerts
2. **Inventory Analysis** - Detailed reorder recommendations
3. **Supplier Performance** - Rankings and comparisons
4. **Route Optimization** - Cost and efficiency analysis
5. **Data Insights** - Exploratory data analysis
6. **Settings** - Customizable thresholds

## 🛠️ Technologies Used

- **Python 3.8+**: Core programming language
- **Pandas & NumPy**: Data manipulation
- **Scikit-learn**: Machine learning
- **Streamlit**: Interactive web dashboard
- **Plotly**: Interactive visualizations
- **Pytest**: Unit testing
- **Power BI**: Business intelligence dashboard

## 📝 Future Enhancements

- [ ] Real-time data integration via APIs
- [ ] Advanced ML models (LSTM, XGBoost)
- [ ] Multi-echelon inventory optimization
- [ ] Automated email alerts
- [ ] Mobile responsive dashboard
- [ ] Integration with ERP systems
- [ ] Natural language query interface
- [ ] Blockchain for supply chain tracking

## 🤝 Contributing

Contributions are welcome! Please follow these steps:

1. Fork the repository
2. Create a feature branch (`git checkout -b feature/AmazingFeature`)
3. Commit your changes (`git commit -m 'Add some AmazingFeature'`)
4. Push to the branch (`git push origin feature/AmazingFeature`)
5. Open a Pull Request

## 📄 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## 👤 Author

**Your Name**
- GitHub: [@yourusername](https://github.com/yourusername)
- LinkedIn: [Your Name](https://linkedin.com/in/yourprofile)
- Email: your.email@example.com

## 🙏 Acknowledgments

- Dataset from [Kaggle Supply Chain Analysis](https://www.kaggle.com/datasets/harshsingh2209/supply-chain-analysis)
- Inspired by real-world supply chain optimization challenges
- Thanks to the open-source community for amazing tools

## 📚 Resources

- [Supply Chain Management Fundamentals](https://example.com)
- [Inventory Optimization Techniques](https://example.com)
- [Machine Learning for Forecasting](https://example.com)

---

⭐ If you find this project useful, please consider giving it a star!

**Built with ❤️ for supply chain optimization**