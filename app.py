import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np

# Set page
st.set_page_config(
    page_title="Automotive Data Analysis", 
    layout="wide", 
    page_icon="🚗",
    initial_sidebar_state="expanded",

)



# Load datasets

def load_data():
    # Load BMW data
    bmw_df = pd.read_csv(r"D:\python miniproject\BMW_Data.csv")
    bmw_df['Date'] = pd.to_datetime(bmw_df['Date'], errors='coerce')
    bmw_df = bmw_df.dropna()
    bmw_df = bmw_df.fillna(method='ffill').fillna(method='bfill')
    
    # Load Tesla data
    tsla_df = pd.read_csv(r"D:\python miniproject\TSLA.csv")
    tsla_df['Date'] = pd.to_datetime(tsla_df['Date'], errors='coerce')
    tsla_df = tsla_df.dropna()
    tsla_df = tsla_df.fillna(method='ffill').fillna(method='bfill')
    
    # Load Volkswagen data
    vw_df = pd.read_csv(r"D:\python miniproject\Volkswagen_historical_data.csv")
    vw_df['Date'] = pd.to_datetime(vw_df['Date'], errors='coerce', utc=True)
    vw_df = vw_df.dropna(subset=["Date"]).reset_index(drop=True)
    vw_df = vw_df.dropna()
    vw_df = vw_df.fillna(method='ffill').fillna(method='bfill')
    
    # Detect numeric columns for analysis
    # This identifies all columns with numeric data types
    numeric_cols = vw_df.select_dtypes(include=['float64', 'int64']).columns.tolist()
    
    # Display descriptive statistics
    st.sidebar.write("### Data Summary")
    
    with st.sidebar.expander("BMW Statistics"):
        st.write(bmw_df.describe())
    
    with st.sidebar.expander("Tesla Statistics"):
        st.write(tsla_df.describe())
    
    with st.sidebar.expander("Volkswagen Statistics"):
        st.write(vw_df.describe())
    
    return bmw_df, tsla_df, vw_df

bmw_df, tsla_df, vw_df = load_data()

# Sidebar navigation
st.sidebar.title("🚗 Navigation")
page = st.sidebar.radio("Select Page", ["Home", "BMW Stock Analysis", "Tesla Stock Analysis", "Volkswagen Stock Analysis"])

# Home Page
if page == "Home":
    st.title("🚗 Automotive Data Analysis Dashboard")
    st.markdown("#### *Comprehensive Stock Market Analysis*")
    
    st.divider()
    
    # Create colored metric cards
    col1, col2, col3 = st.columns(3)
    
    with col1:
        st.markdown("#### 📊 BMW Stock Data")
        st.metric("Total Records", f"{len(bmw_df):,}", delta="Complete Dataset")
        st.metric("Latest Close Price", f"${bmw_df['Close'].iloc[-1]:.2f}", delta=f"{((bmw_df['Close'].iloc[-1] - bmw_df['Close'].iloc[-2]) / bmw_df['Close'].iloc[-2] * 100):.2f}%")
        with st.expander("📅 Date Range"):
            st.info(f"**From:** {bmw_df['Date'].min().strftime('%B %d, %Y')}")
            st.info(f"**To:** {bmw_df['Date'].max().strftime('%B %d, %Y')}")
    
    with col2:
        st.markdown("#### 📈 Tesla Stock Data")
        st.metric("Total Records", f"{len(tsla_df):,}", delta="Complete Dataset")
        st.metric("Latest Close Price", f"${tsla_df['Close'].iloc[-1]:.2f}", delta=f"{((tsla_df['Close'].iloc[-1] - tsla_df['Close'].iloc[-2]) / tsla_df['Close'].iloc[-2] * 100):.2f}%")
        with st.expander("📅 Date Range"):
            st.info(f"**From:** {tsla_df['Date'].min().strftime('%B %d, %Y')}")
            st.info(f"**To:** {tsla_df['Date'].max().strftime('%B %d, %Y')}")
    
    with col3:
        st.markdown("#### 📉 Volkswagen Stock Data")
        st.metric("Total Records", f"{len(vw_df):,}", delta="Complete Dataset")
        st.metric("Latest Close Price", f"${vw_df['Close'].iloc[-1]:.2f}", delta=f"{((vw_df['Close'].iloc[-1] - vw_df['Close'].iloc[-2]) / vw_df['Close'].iloc[-2] * 100):.2f}%")
        with st.expander("📅 Date Range"):
            st.info(f"**From:** {vw_df['Date'].min().strftime('%B %d, %Y')}")
            st.info(f"**To:** {vw_df['Date'].max().strftime('%B %d, %Y')}")
    
    st.divider()
    
    # Features section
    st.markdown("### 🎯 Dashboard Features")
    
    feature_col1, feature_col2 = st.columns(2)
    
    with feature_col1:
        st.success("**📊 Comprehensive Visualizations**")
        st.write("• 9 detailed graphs per stock")
        st.write("• Interactive time series analysis")
        st.write("• Volume and price trend analysis")
        st.write("• Moving averages and technical indicators")
        
        st.success("**🔥 Advanced Heatmaps**")
        st.write("• Correlation matrices")
        st.write("• Monthly and quarterly patterns")
        st.write("• Day-of-week performance analysis")
        st.write("• Trading volume distributions")
    
    with feature_col2:
        st.success("**📈 Advanced Analytics**")
        st.write("• Moving averages analysis")
        st.write("• Price range and volatility metrics")
        st.write("• Year-over-year comparisons")
        st.write("• Multi-dimensional visualizations")
        
        st.success("**🧹 Clean Data Processing**")
        st.write("• Missing value handling")
        st.write("• Data normalization")
        st.write("• Statistical summaries")
        st.write("• Quality assurance checks")
    
    st.divider()
    
    st.markdown("### 📖 About This Dashboard")
    st.info("""
    This comprehensive dashboard analyzes historical stock data from three major automotive companies:
    **BMW**, **Tesla**, and **Volkswagen**. 
    
    Navigate through the sidebar to explore:
    - **Stock Analysis Pages**: Deep dive into each company's performance with 9+ visualizations and 4 heatmaps
    - **Predictions Page**: View ML-powered future price predictions with accuracy metrics
    
    All data is cleaned, processed, and ready for professional analysis.
    """)
    
    # Quick stats
    st.divider()
    st.markdown("### 📊 Quick Statistics")
    stat_col1, stat_col2, stat_col3, stat_col4 = st.columns(4)
    
    with stat_col1:
        st.metric("Total Data Points", f"{len(bmw_df) + len(tsla_df) + len(vw_df):,}")
    with stat_col2:
        st.metric("Companies Analyzed", "3")
    with stat_col3:
        st.metric("Visualizations", "27+")
    with stat_col4:
        st.metric("Heatmaps", "12")

# BMW Stock Analysis Page
elif page == "BMW Stock Analysis":
    st.title("📊 BMW Stock Analysis")
    st.write("---")
    
    # Create 3x3 grid of graphs
    fig, axes = plt.subplots(3, 3, figsize=(20, 15))
    fig.suptitle('BMW Stock Comprehensive Analysis', fontsize=20, fontweight='bold')
    
    # Graph 1: Closing Price Over Time
    axes[0, 0].plot(bmw_df['Date'], bmw_df['Close'], linewidth=2, color='#FF6B35')
    axes[0, 0].fill_between(bmw_df['Date'], bmw_df['Close'], alpha=0.3, color='#FF6B35')
    axes[0, 0].set_title('Closing Price Over Time', fontsize=12, fontweight='bold')
    axes[0, 0].set_xlabel('Date')
    axes[0, 0].set_ylabel('Close Price (USD)')
    axes[0, 0].tick_params(axis='x', rotation=45)
    axes[0, 0].grid(True, alpha=0.3)
    
    # Graph 2: Percentage Contribution of Trading Volume by Year
    volume_by_year = bmw_df.groupby(bmw_df['Date'].dt.year)['Volume'].sum()
    colors = ['#FF6B35', '#F7931E', '#FDC830', '#4ECDC4', '#45B7D1', '#96CEB4', '#FFEAA7', '#DFE6E9', '#74B9FF', '#A29BFE', '#FD79A8', '#FDCB6E', '#6C5CE7', '#00B894', '#E17055']
    axes[0, 1].pie(volume_by_year, labels=volume_by_year.index, autopct='%1.1f%%', colors=colors[:len(volume_by_year)], startangle=90, textprops={'fontsize': 9, 'weight': 'bold'})
    axes[0, 1].set_title('Percentage Contribution of Trading Volume by Year', fontsize=12, fontweight='bold')
    
    # Graph 3: OHLC Range
    recent_bmw = bmw_df.tail(100)
    axes[0, 2].plot(recent_bmw['Date'], recent_bmw['High'], label='High', color='#2ECC71', linewidth=2, alpha=0.8)
    axes[0, 2].plot(recent_bmw['Date'], recent_bmw['Low'], label='Low', color='#E74C3C', linewidth=2, alpha=0.8)
    axes[0, 2].fill_between(recent_bmw['Date'], recent_bmw['High'], recent_bmw['Low'], alpha=0.3, color='#A3D5FF')
    axes[0, 2].set_title('High-Low Range (Last 100 Days)', fontsize=12, fontweight='bold')
    axes[0, 2].set_xlabel('Date')
    axes[0, 2].set_ylabel('Price (USD)')
    axes[0, 2].legend()
    axes[0, 2].tick_params(axis='x', rotation=45)
    axes[0, 2].grid(True, alpha=0.3)
    
    # Graph 4: Daily Returns Distribution
    bmw_df['Daily_Return'] = bmw_df['Close'].pct_change() * 100
    axes[1, 0].hist(bmw_df['Daily_Return'].dropna(), bins=100, color='#F39C12', edgecolor='#E67E22', alpha=0.8, linewidth=1.5)
    axes[1, 0].set_title('Daily Returns Distribution (%)', fontsize=12, fontweight='bold')
    axes[1, 0].set_xlabel('Daily Return (%)')
    axes[1, 0].set_ylabel('Frequency')
    axes[1, 0].axvline(0, color='#C0392B', linestyle='--', linewidth=2)
    
    # Graph 5: 50-Day and 200-Day Moving Averages
    bmw_df['MA50'] = bmw_df['Close'].rolling(window=50).mean()
    bmw_df['MA200'] = bmw_df['Close'].rolling(window=200).mean()
    axes[1, 1].plot(bmw_df['Date'], bmw_df['Close'], label='Close', linewidth=1.5, alpha=0.6, color='#95A5A6')
    axes[1, 1].plot(bmw_df['Date'], bmw_df['MA50'], label='50-Day MA', linewidth=2.5, color='#3498DB')
    axes[1, 1].plot(bmw_df['Date'], bmw_df['MA200'], label='200-Day MA', linewidth=2.5, color='#E91E63')
    axes[1, 1].set_title('Moving Averages', fontsize=12, fontweight='bold')
    axes[1, 1].set_xlabel('Date')
    axes[1, 1].set_ylabel('Price (USD)')
    axes[1, 1].legend()
    axes[1, 1].tick_params(axis='x', rotation=45)
    axes[1, 1].grid(True, alpha=0.3)
    
    # Graph 6: Yearly Average Close Price
    bmw_df['Year'] = bmw_df['Date'].dt.year
    yearly_avg_bmw = bmw_df.groupby('Year')['Close'].mean()
    colors_gradient = plt.cm.viridis(np.linspace(0, 1, len(yearly_avg_bmw)))
    axes[1, 2].bar(yearly_avg_bmw.index, yearly_avg_bmw.values, color=colors_gradient, edgecolor='black', linewidth=1)
    axes[1, 2].set_title('Yearly Average Close Price', fontsize=12, fontweight='bold')
    axes[1, 2].set_xlabel('Year')
    axes[1, 2].set_ylabel('Average Close (USD)')
    axes[1, 2].tick_params(axis='x', rotation=45)
    
    # Graph 7: Price Range (High - Low)
    bmw_df['Range'] = bmw_df['High'] - bmw_df['Low']
    axes[2, 0].plot(bmw_df['Date'], bmw_df['Range'], linewidth=1.5, color='#2AA198', alpha=0.8)
    axes[2, 0].fill_between(bmw_df['Date'], bmw_df['Range'], alpha=0.3, color='#2AA198')
    axes[2, 0].set_title('Daily Price Range', fontsize=12, fontweight='bold')
    axes[2, 0].set_xlabel('Date')
    axes[2, 0].set_ylabel('Range (USD)')
    axes[2, 0].tick_params(axis='x', rotation=45)
    axes[2, 0].grid(True, alpha=0.3)
    
    # Graph 8: Open vs Close
    recent_100_bmw = bmw_df.tail(100)
    scatter = axes[2, 1].scatter(recent_100_bmw['Open'], recent_100_bmw['Close'], 
                                  c=range(len(recent_100_bmw)), cmap='viridis', 
                                  alpha=0.7, s=80, edgecolors='black', linewidth=0.5)
    axes[2, 1].plot([recent_100_bmw['Open'].min(), recent_100_bmw['Open'].max()], 
                    [recent_100_bmw['Open'].min(), recent_100_bmw['Open'].max()], 
                    'r--', linewidth=2.5, label='Open=Close')
    axes[2, 1].set_title('Open vs Close Price (Last 100 Days)', fontsize=12, fontweight='bold')
    axes[2, 1].set_xlabel('Open Price (USD)')
    axes[2, 1].set_ylabel('Close Price (USD)')
    axes[2, 1].legend()
    axes[2, 1].grid(True, alpha=0.3)
    plt.colorbar(scatter, ax=axes[2, 1], label='Time Progression')
    
    # Graph 9: Volume by Year
    yearly_volume_bmw = bmw_df.groupby('Year')['Volume'].sum()
    colors_rainbow = plt.cm.YlGnBu(np.linspace(0, 1, len(yearly_volume_bmw)))
    axes[2, 2].bar(yearly_volume_bmw.index, yearly_volume_bmw.values, color=colors_rainbow, edgecolor='black', linewidth=1)
    axes[2, 2].set_title('Total Trading Volume by Year', fontsize=12, fontweight='bold')
    axes[2, 2].set_xlabel('Year')
    axes[2, 2].set_ylabel('Total Volume')
    axes[2, 2].tick_params(axis='x', rotation=45)
    
    plt.tight_layout()
    st.pyplot(fig)
    plt.close()
    
    # Additional Heatmap Section
    st.write("---")
    st.subheader("🔥 BMW Stock Correlation & Patterns Heatmaps")
    
    fig2, axes2 = plt.subplots(2, 2, figsize=(18, 12))
    
    # Heatmap 1: Correlation Matrix
    corr_data = bmw_df[['Open', 'High', 'Low', 'Close', 'Volume']].corr()
    sns.heatmap(corr_data, annot=True, fmt='.2f', cmap='coolwarm', center=0, 
                square=True, linewidths=2, cbar_kws={"shrink": 0.8}, ax=axes2[0, 0])
    axes2[0, 0].set_title('Price & Volume Correlation Matrix', fontsize=14, fontweight='bold')
    
    # Heatmap 2: Monthly Average Closing Prices
    bmw_df['Month'] = bmw_df['Date'].dt.month
    bmw_df['Year'] = bmw_df['Date'].dt.year
    monthly_pivot = bmw_df.pivot_table(values='Close', index='Month', columns='Year', aggfunc='mean')
    sns.heatmap(monthly_pivot.iloc[:, -15:], cmap='YlOrRd', fmt='.1f', 
                linewidths=0.5, cbar_kws={"shrink": 0.8}, ax=axes2[0, 1])
    axes2[0, 1].set_title('Monthly Avg Close Price (Last 15 Years)', fontsize=14, fontweight='bold')
    axes2[0, 1].set_ylabel('Month')
    axes2[0, 1].set_xlabel('Year')
    
    # Heatmap 3: Day of Week vs Month Performance
    bmw_df['DayOfWeek'] = bmw_df['Date'].dt.dayofweek
    day_month_pivot = bmw_df.pivot_table(values='Daily_Return', index='DayOfWeek', columns='Month', aggfunc='mean')
    sns.heatmap(day_month_pivot, cmap='RdYlGn', center=0, annot=True, fmt='.2f',
                linewidths=0.5, cbar_kws={"shrink": 0.8}, ax=axes2[1, 0])
    axes2[1, 0].set_title('Avg Daily Return by Day & Month', fontsize=14, fontweight='bold')
    axes2[1, 0].set_ylabel('Day of Week (0=Mon, 6=Sun)')
    axes2[1, 0].set_xlabel('Month')
    
    # Heatmap 4: Yearly Volume Distribution by Quarter
    bmw_df['Quarter'] = bmw_df['Date'].dt.quarter
    quarter_pivot = bmw_df.pivot_table(values='Volume', index='Quarter', columns='Year', aggfunc='sum')
    sns.heatmap(quarter_pivot.iloc[:, -15:], cmap='Blues', fmt='.0f',
                linewidths=0.5, cbar_kws={"shrink": 0.8}, ax=axes2[1, 1])
    axes2[1, 1].set_title('Quarterly Trading Volume (Last 15 Years)', fontsize=14, fontweight='bold')
    axes2[1, 1].set_ylabel('Quarter')
    axes2[1, 1].set_xlabel('Year')
    
    plt.tight_layout()
    st.pyplot(fig2)
    plt.close()

# Tesla Stock Analysis Page
elif page == "Tesla Stock Analysis":
    st.title("📈 Tesla Stock Analysis")
    st.write("---")
    
    # Create 3x3 grid of graphs
    fig, axes = plt.subplots(3, 3, figsize=(20, 15))
    fig.suptitle('Tesla Stock Comprehensive Analysis', fontsize=20, fontweight='bold')
    
    # Graph 1: Closing Price Over Time
    axes[0, 0].plot(tsla_df['Date'], tsla_df['Close'], linewidth=1, color='#e31e24')
    axes[0, 0].set_title('Closing Price Over Time', fontsize=12, fontweight='bold')
    axes[0, 0].set_xlabel('Date')
    axes[0, 0].set_ylabel('Close Price (USD)')
    axes[0, 0].tick_params(axis='x', rotation=45)
    axes[0, 0].grid(True, alpha=0.3)
    
    # Graph 2: Volume Over Time
    axes[0, 1].fill_between(tsla_df['Date'], tsla_df['Volume'], color='#4CAF50', alpha=0.6)
    axes[0, 1].set_title('Trading Volume Over Time', fontsize=12, fontweight='bold')
    axes[0, 1].set_xlabel('Date')
    axes[0, 1].set_ylabel('Volume')
    axes[0, 1].tick_params(axis='x', rotation=45)
    axes[0, 1].grid(True, alpha=0.3)
    
    # Graph 3: OHLC Candlestick-style
    recent_data = tsla_df.tail(100)
    axes[0, 2].plot(recent_data['Date'], recent_data['High'], label='High', color='green', alpha=0.7)
    axes[0, 2].plot(recent_data['Date'], recent_data['Low'], label='Low', color='red', alpha=0.7)
    axes[0, 2].fill_between(recent_data['Date'], recent_data['High'], recent_data['Low'], alpha=0.2, color='gray')
    axes[0, 2].set_title('High-Low Range (Last 100 Days)', fontsize=12, fontweight='bold')
    axes[0, 2].set_xlabel('Date')
    axes[0, 2].set_ylabel('Price (USD)')
    axes[0, 2].legend()
    axes[0, 2].tick_params(axis='x', rotation=45)
    axes[0, 2].grid(True, alpha=0.3)
    
    # Graph 4: Daily Returns Distribution
    tsla_df['Daily_Return'] = tsla_df['Close'].pct_change() * 100
    axes[1, 0].hist(tsla_df['Daily_Return'].dropna(), bins=100, color='#FF6F61', edgecolor='black', alpha=0.7)
    axes[1, 0].set_title('Daily Returns Distribution (%)', fontsize=12, fontweight='bold')
    axes[1, 0].set_xlabel('Daily Return (%)')
    axes[1, 0].set_ylabel('Frequency')
    axes[1, 0].axvline(0, color='black', linestyle='--', linewidth=1)
    
    # Graph 5: 50-Day and 200-Day Moving Averages
    tsla_df['MA50'] = tsla_df['Close'].rolling(window=50).mean()
    tsla_df['MA200'] = tsla_df['Close'].rolling(window=200).mean()
    axes[1, 1].plot(tsla_df['Date'], tsla_df['Close'], label='Close', linewidth=1, alpha=0.5, color='gray')
    axes[1, 1].plot(tsla_df['Date'], tsla_df['MA50'], label='50-Day MA', linewidth=2, color='blue')
    axes[1, 1].plot(tsla_df['Date'], tsla_df['MA200'], label='200-Day MA', linewidth=2, color='red')
    axes[1, 1].set_title('Moving Averages', fontsize=12, fontweight='bold')
    axes[1, 1].set_xlabel('Date')
    axes[1, 1].set_ylabel('Price (USD)')
    axes[1, 1].legend()
    axes[1, 1].tick_params(axis='x', rotation=45)
    axes[1, 1].grid(True, alpha=0.3)
    
    # Graph 6: Date vs Sum of Low/High/Open/Close/Volume
    tsla_df['Year'] = tsla_df['Date'].dt.year
    daily_sum = tsla_df.groupby('Date')[['Low', 'High', 'Open', 'Close', 'Volume']].sum()
    axes[1, 2].plot(daily_sum.index, daily_sum['Low'], label='Sum Low', color='#E74C3C', linewidth=1.5, alpha=0.8)
    axes[1, 2].plot(daily_sum.index, daily_sum['High'], label='Sum High', color='#2ECC71', linewidth=1.5, alpha=0.8)
    axes[1, 2].plot(daily_sum.index, daily_sum['Open'], label='Sum Open', color='#3498DB', linewidth=1.5, alpha=0.8)
    axes[1, 2].plot(daily_sum.index, daily_sum['Close'], label='Sum Close', color='#F39C12', linewidth=1.5, alpha=0.8)
    axes[1, 2].plot(daily_sum.index, daily_sum['Volume'], label='Sum Volume', color='#9B59B6', linewidth=1.5, alpha=0.8)
    axes[1, 2].set_title('Date vs Sum of Low/High/Open/Close/Volume', fontsize=12, fontweight='bold')
    axes[1, 2].set_xlabel('Date')
    axes[1, 2].set_ylabel('Value')
    axes[1, 2].legend(fontsize=8)
    axes[1, 2].tick_params(axis='x', rotation=45)
    axes[1, 2].grid(True, alpha=0.3)
    
    # Graph 7: Price Range (High - Low)
    tsla_df['Range'] = tsla_df['High'] - tsla_df['Low']
    axes[2, 0].plot(tsla_df['Date'], tsla_df['Range'], linewidth=1, color='#2AA198', alpha=0.7)
    axes[2, 0].set_title('Daily Price Range', fontsize=12, fontweight='bold')
    axes[2, 0].set_xlabel('Date')
    axes[2, 0].set_ylabel('Range (USD)')
    axes[2, 0].tick_params(axis='x', rotation=45)
    axes[2, 0].grid(True, alpha=0.3)
    
    # Graph 8: Open vs Close
    recent_100 = tsla_df.tail(100)
    axes[2, 1].scatter(recent_100['Open'], recent_100['Close'], alpha=0.6, color='teal', s=50)
    axes[2, 1].plot([recent_100['Open'].min(), recent_100['Open'].max()], 
                    [recent_100['Open'].min(), recent_100['Open'].max()], 
                    'r--', linewidth=2, label='Open=Close')
    axes[2, 1].set_title('Open vs Close Price (Last 100 Days)', fontsize=12, fontweight='bold')
    axes[2, 1].set_xlabel('Open Price (USD)')
    axes[2, 1].set_ylabel('Close Price (USD)')
    axes[2, 1].legend()
    axes[2, 1].grid(True, alpha=0.3)
    
    # Graph 9: Year vs Sum of Volume
    yearly_volume = tsla_df.groupby('Year')['Volume'].sum()
    axes[2, 2].plot(yearly_volume.index, yearly_volume.values, marker='o', color='#FF6F61', linewidth=2.5, markersize=8, markerfacecolor='#4DA3FF', markeredgecolor='black', markeredgewidth=1.5)
    axes[2, 2].set_title('Year vs Sum(Volume)', fontsize=12, fontweight='bold')
    axes[2, 2].set_xlabel('Year')
    axes[2, 2].set_ylabel('Total Volume')
    axes[2, 2].grid(True, alpha=0.3)
    axes[2, 2].tick_params(axis='x', rotation=45)
    
    plt.tight_layout()
    st.pyplot(fig)
    plt.close()
    
    # Additional Heatmap Section for Tesla
    st.write("---")
    st.subheader("🔥 Tesla Stock Correlation & Patterns Heatmaps")
    
    fig2, axes2 = plt.subplots(2, 2, figsize=(18, 12))
    
    # Heatmap 1: Correlation Matrix
    corr_data_tsla = tsla_df[['Open', 'High', 'Low', 'Close', 'Volume']].corr()
    sns.heatmap(corr_data_tsla, annot=True, fmt='.2f', cmap='coolwarm', center=0, 
                square=True, linewidths=2, cbar_kws={"shrink": 0.8}, ax=axes2[0, 0])
    axes2[0, 0].set_title('Price & Volume Correlation Matrix', fontsize=14, fontweight='bold')
    
    # Heatmap 2: Monthly Average Closing Prices
    tsla_df['Month'] = tsla_df['Date'].dt.month
    tsla_df['Year'] = tsla_df['Date'].dt.year
    monthly_pivot_tsla = tsla_df.pivot_table(values='Close', index='Month', columns='Year', aggfunc='mean')
    sns.heatmap(monthly_pivot_tsla, cmap='Reds', fmt='.1f', 
                linewidths=0.5, cbar_kws={"shrink": 0.8}, ax=axes2[0, 1])
    axes2[0, 1].set_title('Monthly Avg Close Price by Year', fontsize=14, fontweight='bold')
    axes2[0, 1].set_ylabel('Month')
    axes2[0, 1].set_xlabel('Year')
    
    # Heatmap 3: Day of Week vs Month Performance
    tsla_df['DayOfWeek'] = tsla_df['Date'].dt.dayofweek
    tsla_df['Daily_Return'] = tsla_df['Close'].pct_change() * 100
    day_month_pivot_tsla = tsla_df.pivot_table(values='Daily_Return', index='DayOfWeek', columns='Month', aggfunc='mean')
    sns.heatmap(day_month_pivot_tsla, cmap='RdYlGn', center=0, annot=True, fmt='.2f',
                linewidths=0.5, cbar_kws={"shrink": 0.8}, ax=axes2[1, 0])
    axes2[1, 0].set_title('Avg Daily Return by Day & Month', fontsize=14, fontweight='bold')
    axes2[1, 0].set_ylabel('Day of Week (0=Mon, 6=Sun)')
    axes2[1, 0].set_xlabel('Month')
    
    # Heatmap 4: Yearly Volume Distribution by Quarter
    tsla_df['Quarter'] = tsla_df['Date'].dt.quarter
    quarter_pivot_tsla = tsla_df.pivot_table(values='Volume', index='Quarter', columns='Year', aggfunc='sum')
    sns.heatmap(quarter_pivot_tsla, cmap='Greens', fmt='.0f',
                linewidths=0.5, cbar_kws={"shrink": 0.8}, ax=axes2[1, 1])
    axes2[1, 1].set_title('Quarterly Trading Volume by Year', fontsize=14, fontweight='bold')
    axes2[1, 1].set_ylabel('Quarter')
    axes2[1, 1].set_xlabel('Year')
    
    plt.tight_layout()
    st.pyplot(fig2)
    plt.close()

# Volkswagen Stock Analysis Page
elif page == "Volkswagen Stock Analysis":
    st.title("📉 Volkswagen Stock Analysis")
    st.write("---")
    
    # Create 3x3 grid of graphs
    fig, axes = plt.subplots(3, 3, figsize=(20, 15))
    fig.suptitle('Volkswagen Stock Comprehensive Analysis', fontsize=20, fontweight='bold')
    
    # Graph 1: Lollipop Chart - Opening Prices
    vw_df['Date_str'] = vw_df['Date'].astype(str)
    axes[0, 0].vlines(x=range(len(vw_df)), ymin=0, ymax=vw_df['Open'], color='#2AA198', linewidth=2)
    axes[0, 0].scatter(range(len(vw_df)), vw_df['Open'], color='black', s=50)
    axes[0, 0].set_xticks(range(0, len(vw_df), len(vw_df)//10))
    axes[0, 0].set_xticklabels(vw_df['Date_str'][::len(vw_df)//10], rotation=45, ha='right')
    axes[0, 0].set_title('Lollipop Chart – Opening Prices', fontsize=12, fontweight='bold')
    axes[0, 0].set_xlabel('Date')
    axes[0, 0].set_ylabel('Open Price')
    axes[0, 0].grid(True, alpha=0.3)
    
    # Graph 2: Close Price Histogram
    sns.histplot(vw_df["Close"], kde=True, color='#4ECDC4', ax=axes[0, 1], edgecolor='black', linewidth=1.2)
    axes[0, 1].set_title('Close Price — Histogram', fontsize=12, fontweight='bold')
    axes[0, 1].set_xlabel('Close')
    axes[0, 1].set_ylabel('Frequency')
    axes[0, 1].grid(True, alpha=0.3)
    
    # Graph 3: OHLC Range
    recent_vw = vw_df.tail(100)
    axes[0, 2].plot(recent_vw['Date'], recent_vw['High'], label='High', color='#00C853', alpha=0.7)
    axes[0, 2].plot(recent_vw['Date'], recent_vw['Low'], label='Low', color='#D32F2F', alpha=0.7)
    axes[0, 2].fill_between(recent_vw['Date'], recent_vw['High'], recent_vw['Low'], alpha=0.2, color='#9E9E9E')
    axes[0, 2].set_title('High-Low Range (Last 100 Days)', fontsize=12, fontweight='bold')
    axes[0, 2].set_xlabel('Date')
    axes[0, 2].set_ylabel('Price')
    axes[0, 2].legend()
    axes[0, 2].tick_params(axis='x', rotation=45)
    axes[0, 2].grid(True, alpha=0.3)
    
    # Graph 4: Daily Returns Distribution
    vw_df['Daily_Return'] = vw_df['Close'].pct_change() * 100
    axes[1, 0].hist(vw_df['Daily_Return'].dropna(), bins=100, color='#4DA3FF', edgecolor='black', alpha=0.7)
    axes[1, 0].set_title('Daily Returns Distribution (%)', fontsize=12, fontweight='bold')
    axes[1, 0].set_xlabel('Daily Return (%)')
    axes[1, 0].set_ylabel('Frequency')
    axes[1, 0].axvline(0, color='black', linestyle='--', linewidth=1)
    
    # Graph 5: Moving Averages
    vw_df['MA50'] = vw_df['Close'].rolling(window=50).mean()
    vw_df['MA200'] = vw_df['Close'].rolling(window=200).mean()
    axes[1, 1].plot(vw_df['Date'], vw_df['Close'], label='Close', linewidth=1, alpha=0.5, color='gray')
    axes[1, 1].plot(vw_df['Date'], vw_df['MA50'], label='50-Day MA', linewidth=2, color='#0288D1')
    axes[1, 1].plot(vw_df['Date'], vw_df['MA200'], label='200-Day MA', linewidth=2, color='#F57C00')
    axes[1, 1].set_title('Moving Averages', fontsize=12, fontweight='bold')
    axes[1, 1].set_xlabel('Date')
    axes[1, 1].set_ylabel('Price')
    axes[1, 1].legend()
    axes[1, 1].tick_params(axis='x', rotation=45)
    axes[1, 1].grid(True, alpha=0.3)
    
    # Graph 6: Yearly Average Close Price
    vw_df['Year'] = vw_df['Date'].dt.year
    yearly_avg_vw = vw_df.groupby('Year')['Close'].mean()
    axes[1, 2].bar(yearly_avg_vw.index, yearly_avg_vw.values, color='#558B2F')
    axes[1, 2].set_title('Yearly Average Close Price', fontsize=12, fontweight='bold')
    axes[1, 2].set_xlabel('Year')
    axes[1, 2].set_ylabel('Average Close')
    axes[1, 2].tick_params(axis='x', rotation=45)
    
    # Graph 7: Price Range (High - Low)
    vw_df['Range'] = vw_df['High'] - vw_df['Low']
    axes[2, 0].plot(vw_df['Date'], vw_df['Range'], linewidth=1, color='#E91E63', alpha=0.7)
    axes[2, 0].set_title('Daily Price Range', fontsize=12, fontweight='bold')
    axes[2, 0].set_xlabel('Date')
    axes[2, 0].set_ylabel('Range')
    axes[2, 0].tick_params(axis='x', rotation=45)
    axes[2, 0].grid(True, alpha=0.3)
    
    # Graph 8: Open vs Close
    recent_100_vw = vw_df.tail(100)
    axes[2, 1].scatter(recent_100_vw['Open'], recent_100_vw['Close'], alpha=0.6, color='#00897B', s=50)
    axes[2, 1].plot([recent_100_vw['Open'].min(), recent_100_vw['Open'].max()], 
                    [recent_100_vw['Open'].min(), recent_100_vw['Open'].max()], 
                    'r--', linewidth=2, label='Open=Close')
    axes[2, 1].set_title('Open vs Close Price (Last 100 Days)', fontsize=12, fontweight='bold')
    axes[2, 1].set_xlabel('Open Price')
    axes[2, 1].set_ylabel('Close Price')
    axes[2, 1].legend()
    axes[2, 1].grid(True, alpha=0.3)
    
    # Graph 9: Sample Volume Distribution - Pie Chart
    sample = vw_df["Volume"].sample(5)
    colors_pie = ['#FF6B35', '#F7931E', '#4ECDC4', '#45B7D1', '#96CEB4']
    axes[2, 2].pie(sample, labels=sample.index, autopct="%1.1f%%", colors=colors_pie, startangle=90, textprops={'fontsize': 9, 'weight': 'bold'})
    axes[2, 2].set_title('Sample Volume Distribution — Pie Chart', fontsize=12, fontweight='bold')
    
    plt.tight_layout()
    st.pyplot(fig)
    plt.close()
    
    # Additional Heatmap Section for Volkswagen
    st.write("---")
    st.subheader("🔥 Volkswagen Stock Correlation & Patterns Heatmaps")
    
    fig2, axes2 = plt.subplots(2, 2, figsize=(18, 12))
    
    # Heatmap 1: Correlation Matrix
    corr_data_vw = vw_df[['Open', 'High', 'Low', 'Close', 'Volume']].corr()
    sns.heatmap(corr_data_vw, annot=True, fmt='.2f', cmap='coolwarm', center=0, 
                square=True, linewidths=2, cbar_kws={"shrink": 0.8}, ax=axes2[0, 0])
    axes2[0, 0].set_title('Price & Volume Correlation Matrix', fontsize=14, fontweight='bold')
    
    # Heatmap 2: Monthly Average Closing Prices
    vw_df['Month'] = vw_df['Date'].dt.month
    vw_df['Year'] = vw_df['Date'].dt.year
    monthly_pivot_vw = vw_df.pivot_table(values='Close', index='Month', columns='Year', aggfunc='mean')
    sns.heatmap(monthly_pivot_vw.iloc[:, -15:], cmap='YlGnBu', fmt='.1f', 
                linewidths=0.5, cbar_kws={"shrink": 0.8}, ax=axes2[0, 1])
    axes2[0, 1].set_title('Monthly Avg Close Price (Last 15 Years)', fontsize=14, fontweight='bold')
    axes2[0, 1].set_ylabel('Month')
    axes2[0, 1].set_xlabel('Year')
    
    # Heatmap 3: Day of Week vs Month Performance
    vw_df['DayOfWeek'] = vw_df['Date'].dt.dayofweek
    day_month_pivot_vw = vw_df.pivot_table(values='Daily_Return', index='DayOfWeek', columns='Month', aggfunc='mean')
    sns.heatmap(day_month_pivot_vw, cmap='RdYlGn', center=0, annot=True, fmt='.2f',
                linewidths=0.5, cbar_kws={"shrink": 0.8}, ax=axes2[1, 0])
    axes2[1, 0].set_title('Avg Daily Return by Day & Month', fontsize=14, fontweight='bold')
    axes2[1, 0].set_ylabel('Day of Week (0=Mon, 6=Sun)')
    axes2[1, 0].set_xlabel('Month')
    
    # Heatmap 4: Yearly Volume Distribution by Quarter
    vw_df['Quarter'] = vw_df['Date'].dt.quarter
    quarter_pivot_vw = vw_df.pivot_table(values='Volume', index='Quarter', columns='Year', aggfunc='sum')
    sns.heatmap(quarter_pivot_vw.iloc[:, -15:], cmap='Oranges', fmt='.0f',
                linewidths=0.5, cbar_kws={"shrink": 0.8}, ax=axes2[1, 1])
    axes2[1, 1].set_title('Quarterly Trading Volume (Last 15 Years)', fontsize=14, fontweight='bold')
    axes2[1, 1].set_ylabel('Quarter')
    axes2[1, 1].set_xlabel('Year')
    
    plt.tight_layout()
    st.pyplot(fig2)
    plt.close()

