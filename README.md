# E-commerce Delivery Analytics - ML Project

## 📋 Project Overview
Machine Learning project to predict delivery delays and refund requests in e-commerce delivery data from platforms like JioMart, Blinkit, and Swiggy Instamart.

## 🎯 Objectives
1. **Predict Delivery Delays** - Classify orders that will be delayed
2. **Predict Refund Requests** - Identify orders likely to request refunds

## 📊 Dataset
- **File**: `archive/Ecommerce_Delivery_Analytics_New.csv`
- **Records**: 100,000+ orders
- **Features**: Order ID, Platform, Delivery Time, Product Category, Order Value, Customer Feedback, Service Rating, etc.

## 🚀 How to Run

### Step 1: Install Dependencies
```bash
pip install -r requirements.txt
```

### Step 2: Run the Main Script
```bash
python main.py
```

## 📈 What the Script Does

1. **Data Loading & Exploration**
   - Load and analyze the dataset
   - Display statistics and distributions

2. **Data Visualization**
   - Delivery delay by platform
   - Service rating distribution
   - Delivery time distribution
   - Correlation heatmap

3. **Data Preprocessing**
   - Encode categorical variables
   - Scale numerical features
   - Prepare train/test splits

4. **Model Training** (4 algorithms tested)
   - Logistic Regression
   - Decision Tree
   - Random Forest
   - Gradient Boosting

5. **Evaluation**
   - Accuracy scores
   - AUC-ROC scores
   - Classification reports
   - Feature importance

6. **Results**
   - Model comparison charts
   - CSV reports
   - Visualization files

## 📁 Output Files

### Visualizations (in `visualizations/` folder)
- `delivery_delay_by_platform.png`
- `service_rating_distribution.png`
- `delivery_time_distribution.png`
- `correlation_heatmap.png`
- `feature_importance_delay.png`
- `model_comparison.png`

### Results
- `results_delivery_delay.csv` - Model performance for delay prediction
- `results_refund_request.csv` - Model performance for refund prediction

## 🔍 Key Features Used
- Platform (JioMart, Blinkit, Swiggy Instamart)
- Delivery Time (Minutes)
- Product Category
- Order Value (INR)
- Service Rating

## 📊 Expected Results
- Multiple models trained and compared
- Best model identified for each prediction task
- Visual insights into delivery patterns
- Actionable metrics for business decisions

## 🎓 Learning Outcomes
- End-to-end ML pipeline development
- Classification model comparison
- Feature engineering
- Model evaluation techniques
- Data visualization best practices

## 💡 Next Steps
1. Hyperparameter tuning for best models
2. Add more advanced models (XGBoost, Neural Networks)
3. Cross-validation for robust evaluation
4. Feature engineering (time-based features, customer segments)
5. Deploy model as API or web application
