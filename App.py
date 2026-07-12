import streamlit as st
import pandas as pd
import numpy as np

# -----------------------------
# PAGE CONFIGURATION
# -----------------------------
st.set_page_config(
    page_title="Sales Forecasting Dashboard",
    page_icon="📊",
    layout="wide"
)

st.title("📊 Sales Forecasting & Demand Intelligence Dashboard")

# -----------------------------
# LOAD DATA
# -----------------------------
@st.cache_data
def load_data():
    df = pd.read_csv("train.csv")

    df["Order Date"] = pd.to_datetime(df["Order Date"], dayfirst=True)
    df["Ship Date"] = pd.to_datetime(df["Ship Date"], dayfirst=True)

    return df

df = load_data()

# -----------------------------
# LOAD CLUSTER DATA
# -----------------------------
@st.cache_data
def load_cluster():
    return pd.read_csv("cluster_data.csv")

cluster = load_cluster()

# -----------------------------
# SIDEBAR
# -----------------------------
page = st.sidebar.selectbox(
    "Navigation",
    [
        "Sales Overview",
        "Forecast Explorer",
        "Anomaly Report",
        "Demand Segments"
    ]
)

# ===================================================
# SALES OVERVIEW
# ===================================================

if page == "Sales Overview":

    st.header("📈 Sales Overview Dashboard")

    # ---------------- KPI CARDS ----------------

    total_sales = df["Sales"].sum()

    total_orders = df["Order ID"].nunique()

    average_sale = df["Sales"].mean()

    total_customers = df["Customer ID"].nunique()

    col1, col2, col3, col4 = st.columns(4)

    col1.metric("Total Sales", f"${total_sales:,.2f}")

    col2.metric("Total Orders", total_orders)

    col3.metric("Average Sale", f"${average_sale:.2f}")

    col4.metric("Customers", total_customers)

    st.divider()

    # ---------------- SALES BY YEAR ----------------

    st.subheader("Sales by Year")

    yearly = (
        df.groupby(df["Order Date"].dt.year)["Sales"]
        .sum()
    )

    st.bar_chart(yearly)

    # ---------------- MONTHLY SALES ----------------

    st.subheader("Monthly Sales Trend")

    monthly = (
        df.resample("ME", on="Order Date")["Sales"]
        .sum()
    )

    st.line_chart(monthly)

    # ---------------- REGION FILTER ----------------

    st.subheader("Sales by Region")

    region = st.selectbox(
        "Select Region",
        sorted(df["Region"].unique())
    )

    region_df = df[df["Region"] == region]

    region_sales = (
        region_df.groupby("Category")["Sales"]
        .sum()
    )

    st.bar_chart(region_sales)

    # ---------------- CATEGORY FILTER ----------------

    st.subheader("Category Trend")

    category = st.selectbox(
        "Select Category",
        sorted(df["Category"].unique())
    )

    cat_df = df[df["Category"] == category]

    cat_monthly = (
        cat_df.resample(
            "ME",
            on="Order Date"
        )["Sales"]
        .sum()
    )

    st.line_chart(cat_monthly)

    # ---------------- TOP PRODUCTS ----------------

    st.subheader("Top 10 Products")

    top_products = (
        df.groupby("Product Name")["Sales"]
        .sum()
        .sort_values(ascending=False)
        .head(10)
    )

    st.dataframe(top_products)

    # ---------------- CATEGORY SALES ----------------

    st.subheader("Category Wise Sales")

    category_sales = (
        df.groupby("Category")["Sales"]
        .sum()
    )

    st.bar_chart(category_sales)

    # ---------------- REGION SALES ----------------

    st.subheader("Region Wise Sales")

    region_sales = (
        df.groupby("Region")["Sales"]
        .sum()
    )

    st.bar_chart(region_sales)

    # ---------------- DATA PREVIEW ----------------

    st.subheader("Dataset Preview")

    st.dataframe(df.head(20))

# ===================================================
# FORECAST EXPLORER
# ===================================================

elif page == "Forecast Explorer":

    st.header("📈 Forecast Explorer")

    st.subheader("Model Comparison")

    comparison = pd.DataFrame({

        "Model": ["SARIMA", "Prophet", "XGBoost"],

        "MAE": [19954.91, 20544.84, 13936.14],

        "RMSE": [20808.09, 22591.86, 16693.20],

        "MAPE (%)": [21.17, 22.14, 13.93],

        "Forecast Month 1": [46755.85, 87691.95, 45937.92],

        "Forecast Month 2": [39418.30, 91364.85, 33630.50],

        "Forecast Month 3": [72183.11, 87816.65, 60780.54]

    })

    st.dataframe(comparison, use_container_width=True)

    st.divider()

    st.subheader("Best Model")

    st.success("✅ XGBoost is selected as the best forecasting model because it has the lowest MAE, RMSE, and MAPE.")

    col1, col2, col3 = st.columns(3)

    col1.metric("MAE", "13,936.14")

    col2.metric("RMSE", "16,693.20")

    col3.metric("MAPE", "13.93%")

    st.divider()

    st.subheader("XGBoost Forecast (Next 3 Months)")

    forecast = pd.DataFrame({

        "Month": ["Month 1", "Month 2", "Month 3"],

        "Forecast Sales": [

            45937.92,

            33630.50,

            60780.54

        ]

    })

    st.dataframe(forecast, use_container_width=True)

    st.line_chart(
        forecast.set_index("Month")
    )

    st.divider()

    st.subheader("Business Recommendation")

    st.write(
        """
        - XGBoost produced the lowest forecasting errors among all models.
        - It is recommended for production forecasting.
        - Forecasts indicate expected sales for the next three months, helping with inventory planning and business decision-making.
        """
    )

# ===================================================
# ANOMALY REPORT
# ===================================================

elif page == "Anomaly Report":

    st.header("🚨 Anomaly Report")

    st.write(
        "This page identifies unusual sales patterns using weekly sales analysis."
    )

    # -----------------------------
    # Weekly Sales
    # -----------------------------

    weekly_sales = (
        df.resample(
            "W",
            on="Order Date"
        )["Sales"]
        .sum()
        .reset_index()
    )

    st.subheader("Weekly Sales Trend")

    st.line_chart(
        weekly_sales.set_index("Order Date")
    )

    st.divider()

    # -----------------------------
    # Detect anomalies using IQR
    # -----------------------------

    Q1 = weekly_sales["Sales"].quantile(0.25)

    Q3 = weekly_sales["Sales"].quantile(0.75)

    IQR = Q3 - Q1

    lower = Q1 - 1.5 * IQR

    upper = Q3 + 1.5 * IQR

    anomalies = weekly_sales[
        (weekly_sales["Sales"] < lower)
        |
        (weekly_sales["Sales"] > upper)
    ]

    st.subheader("Detected Anomalies")

    st.dataframe(anomalies)

    st.divider()

    st.subheader("Highest Sales Weeks")

    highest = weekly_sales.sort_values(
        "Sales",
        ascending=False
    ).head(10)

    st.dataframe(highest)

    st.divider()

    st.subheader("Lowest Sales Weeks")

    lowest = weekly_sales.sort_values(
        "Sales"
    ).head(10)

    st.dataframe(lowest)

    st.divider()

    st.subheader("Summary")

    st.metric(
        "Total Weekly Records",
        len(weekly_sales)
    )

    st.metric(
        "Anomalies Detected",
        len(anomalies)
    )

    st.success(
        "Anomalies represent unusually high or low sales compared to the normal weekly sales distribution."
    )

    st.info(
        """
Possible reasons for anomalies:

• Seasonal demand

• Festival sales

• Promotional offers

• Stock shortages

• Supply chain disruptions
"""
    )
# ===================================================
# ANOMALY REPORT
# ===================================================

elif page == "Anomaly Report":

    st.header("🚨 Anomaly Report")

    st.write(
        "This page identifies unusual sales patterns using weekly sales analysis."
    )

    # -----------------------------
    # Weekly Sales
    # -----------------------------

    weekly_sales = (
        df.resample(
            "W",
            on="Order Date"
        )["Sales"]
        .sum()
        .reset_index()
    )

    st.subheader("Weekly Sales Trend")

    st.line_chart(
        weekly_sales.set_index("Order Date")
    )

    st.divider()

    # -----------------------------
    # Detect anomalies using IQR
    # -----------------------------

    Q1 = weekly_sales["Sales"].quantile(0.25)

    Q3 = weekly_sales["Sales"].quantile(0.75)

    IQR = Q3 - Q1

    lower = Q1 - 1.5 * IQR

    upper = Q3 + 1.5 * IQR

    anomalies = weekly_sales[
        (weekly_sales["Sales"] < lower)
        |
        (weekly_sales["Sales"] > upper)
    ]

    st.subheader("Detected Anomalies")

    st.dataframe(anomalies)

    st.divider()

    st.subheader("Highest Sales Weeks")

    highest = weekly_sales.sort_values(
        "Sales",
        ascending=False
    ).head(10)

    st.dataframe(highest)

    st.divider()

    st.subheader("Lowest Sales Weeks")

    lowest = weekly_sales.sort_values(
        "Sales"
    ).head(10)

    st.dataframe(lowest)

    st.divider()

    st.subheader("Summary")

    st.metric(
        "Total Weekly Records",
        len(weekly_sales)
    )

    st.metric(
        "Anomalies Detected",
        len(anomalies)
    )

    st.success(
        "Anomalies represent unusually high or low sales compared to the normal weekly sales distribution."
    )

    st.info(
        """
Possible reasons for anomalies:

• Seasonal demand

• Festival sales

• Promotional offers

• Stock shortages

• Supply chain disruptions
"""
    )
# ===================================================
# DEMAND SEGMENTS
# ===================================================

elif page == "Demand Segments":

    st.header("📦 Product Demand Segmentation")

    st.write(
        "This page displays the product demand segments generated using K-Means Clustering."
    )

    # -----------------------------
    # Load Cluster Data
    # -----------------------------

    cluster = pd.read_csv("cluster_data.csv")

    # -----------------------------
    # Dataset Preview
    # -----------------------------

    st.subheader("Cluster Dataset")

    st.dataframe(cluster)

    st.divider()

    # -----------------------------
    # Cluster Distribution
    # -----------------------------

    st.subheader("Demand Segment Distribution")

    cluster_count = cluster["Demand Segment"].value_counts()

    st.bar_chart(cluster_count)

    st.divider()

    # -----------------------------
    # Total Sales by Demand Segment
    # -----------------------------

    st.subheader("Total Sales by Demand Segment")

    sales_segment = cluster.groupby(

        "Demand Segment"

    )["Total Sales"].sum()

    st.bar_chart(sales_segment)

    st.divider()

    # -----------------------------
    # Average Order Value
    # -----------------------------

    st.subheader("Average Order Value by Demand Segment")

    avg_order = cluster.groupby(

        "Demand Segment"

    )["Average Order Value"].mean()

    st.bar_chart(avg_order)

    st.divider()

    # -----------------------------
    # Growth Rate
    # -----------------------------

    st.subheader("Growth Rate by Demand Segment")

    growth = cluster.groupby(

        "Demand Segment"

    )["Growth Rate"].mean()

    st.bar_chart(growth)

    st.divider()

    # -----------------------------
    # Volatility
    # -----------------------------

    st.subheader("Sales Volatility")

    volatility = cluster.groupby(

        "Demand Segment"

    )["Volatility"].mean()

    st.bar_chart(volatility)

    st.divider()

    # -----------------------------
    # Segment Selection
    # -----------------------------

    option = st.selectbox(

        "Choose Demand Segment",

        sorted(cluster["Demand Segment"].unique())

    )

    selected = cluster[

        cluster["Demand Segment"] == option

    ]

    st.subheader(f"{option} Products")

    st.dataframe(selected)

    st.divider()

    # -----------------------------
    # Stocking Strategy
    # -----------------------------

    st.subheader("Recommended Stocking Strategy")

    if option == "High Volume, Stable Demand":

        st.success("""
Maintain high inventory levels.

Use automatic replenishment.

Monitor demand regularly.
""")

    elif option == "Growing Demand":

        st.info("""
Increase stock gradually.

Track demand trends closely.

Prepare for higher future demand.
""")

    elif option == "Low Volume, High Volatility":

        st.warning("""
Maintain limited inventory.

Avoid overstocking.

Restock only when required.
""")

    else:

        st.error("""
Reduce inventory.

Offer promotional discounts.

Clear slow-moving products.
""")

    st.divider()

    # -----------------------------
    # Summary Metrics
    # -----------------------------

    col1, col2 = st.columns(2)

    col1.metric(

        "Total Sub-Categories",

        cluster.shape[0]

    )

    col2.metric(

        "Total Demand Segments",

        cluster["Demand Segment"].nunique()

    )

    st.success("Demand segmentation helps businesses optimize inventory management and improve stocking decisions.")
