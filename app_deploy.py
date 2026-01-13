"""
TradePro AI - Main Deployment App
==================================
Combined app with all features for Streamlit Cloud deployment.
"""

import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import yfinance as yf
from datetime import datetime
import pytz

# Page Config
st.set_page_config(
    page_title="TradePro AI | Stock Trading Platform",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Theme CSS
def apply_theme():
    st.markdown("""
    <style>
        @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');
        * { font-family: 'Inter', sans-serif; }
        .stApp { background: linear-gradient(135deg, #0a0f1a 0%, #1a1f2e 100%); }
        [data-testid="stSidebar"] { background: #111827; }
        #MainMenu, footer, header { visibility: hidden; }
        .main .block-container { padding: 1rem; max-width: 100%; }
        @media (min-width: 768px) { .main .block-container { padding: 2rem; } }
        h1, h2, h3, p { color: #f8fafc !important; }
        .card { background: #1e293b; border: 1px solid #334155; border-radius: 12px; padding: 16px; margin: 10px 0; }
    </style>
    """, unsafe_allow_html=True)

# Data Functions
@st.cache_data(ttl=60)
def get_stock_data(ticker, interval="5m", period="5d"):
    try:
        df = yf.download(ticker, period=period, interval=interval, progress=False)
        if df.empty: return None
        if isinstance(df.columns, pd.MultiIndex):
            df.columns = df.columns.get_level_values(0)
        df.reset_index(inplace=True)
        if 'Datetime' in df.columns:
            df.rename(columns={'Datetime': 'Date'}, inplace=True)
        return df
    except: 
        return None

@st.cache_data(ttl=3600)
def get_historical_data(ticker, period="6mo"):
    try:
        df = yf.download(ticker, period=period, interval="1d", progress=False)
        if df.empty: return None
        if isinstance(df.columns, pd.MultiIndex):
            df.columns = df.columns.get_level_values(0)
        df.reset_index(inplace=True)
        return df
    except: 
        return None

def calculate_rsi(series, period=14):
    delta = series.diff()
    gain = delta.where(delta > 0, 0).rolling(period).mean()
    loss = (-delta.where(delta < 0, 0)).rolling(period).mean()
    rs = gain / loss
    return 100 - (100 / (1 + rs))

def predict_next_candle(df):
    """Simple prediction based on momentum and RSI"""
    if df is None or len(df) < 20:
        return {'direction': 'NEUTRAL', 'confidence': 50, 'predicted_ohlc': {'open': 0, 'high': 0, 'low': 0, 'close': 0, 'color': 'gray'}}
    
    close = df['Close']
    rsi = calculate_rsi(close).iloc[-1]
    momentum = (close.iloc[-1] - close.iloc[-5]) / close.iloc[-5] * 100
    sma_20 = close.rolling(20).mean().iloc[-1]
    current = close.iloc[-1]
    
    # Score
    score = 0
    if rsi < 30: score += 2
    elif rsi > 70: score -= 2
    if momentum > 0: score += 1
    else: score -= 1
    if current > sma_20: score += 1
    else: score -= 1
    
    # Prediction
    if score >= 2:
        direction = 'BULLISH'
        confidence = min(85, 60 + score * 5)
        change = abs(momentum) * 0.3
    elif score <= -2:
        direction = 'BEARISH'
        confidence = min(85, 60 + abs(score) * 5)
        change = -abs(momentum) * 0.3
    else:
        direction = 'NEUTRAL'
        confidence = 50
        change = 0
    
    # Predicted OHLC
    pred_close = current * (1 + change/100)
    volatility = df['High'].iloc[-5:].max() - df['Low'].iloc[-5:].min()
    
    return {
        'direction': direction,
        'confidence': confidence,
        'predicted_ohlc': {
            'open': current,
            'high': pred_close + volatility * 0.3,
            'low': pred_close - volatility * 0.3,
            'close': pred_close,
            'color': 'green' if direction == 'BULLISH' else 'red' if direction == 'BEARISH' else 'gray'
        }
    }

def create_chart(df, prediction=None):
    """Create candlestick chart"""
    fig = make_subplots(rows=3, cols=1, shared_xaxes=True, 
                        vertical_spacing=0.03, row_heights=[0.6, 0.2, 0.2])
    
    # Candlestick
    fig.add_trace(go.Candlestick(
        x=df['Date'], open=df['Open'], high=df['High'], low=df['Low'], close=df['Close'],
        name='Price', increasing_fillcolor='#10b981', decreasing_fillcolor='#ef4444'
    ), row=1, col=1)
    
    # EMAs
    if len(df) >= 9:
        fig.add_trace(go.Scatter(x=df['Date'], y=df['Close'].ewm(span=9).mean(),
                                  name='EMA 9', line=dict(color='#fbbf24', width=1)), row=1, col=1)
    if len(df) >= 21:
        fig.add_trace(go.Scatter(x=df['Date'], y=df['Close'].ewm(span=21).mean(),
                                  name='EMA 21', line=dict(color='#3b82f6', width=1)), row=1, col=1)
    
    # Predicted candle
    if prediction:
        last_date = df['Date'].iloc[-1]
        delta = df['Date'].iloc[-1] - df['Date'].iloc[-2] if len(df) > 1 else pd.Timedelta(minutes=5)
        ohlc = prediction['predicted_ohlc']
        color = '#00ffff' if ohlc['color'] == 'green' else '#ff00ff'
        
        fig.add_trace(go.Candlestick(
            x=[last_date + delta],
            open=[ohlc['open']], high=[ohlc['high']], low=[ohlc['low']], close=[ohlc['close']],
            name='Predicted', increasing_fillcolor=color, decreasing_fillcolor=color,
            increasing_line_color=color, decreasing_line_color=color
        ), row=1, col=1)
    
    # RSI
    if len(df) >= 14:
        rsi = calculate_rsi(df['Close'])
        fig.add_trace(go.Scatter(x=df['Date'], y=rsi, name='RSI', line=dict(color='#8b5cf6')), row=2, col=1)
        fig.add_hline(y=70, line=dict(color='#ef4444', dash='dash'), row=2, col=1)
        fig.add_hline(y=30, line=dict(color='#10b981', dash='dash'), row=2, col=1)
    
    # Volume
    colors = ['#10b981' if df['Close'].iloc[i] >= df['Open'].iloc[i] else '#ef4444' for i in range(len(df))]
    fig.add_trace(go.Bar(x=df['Date'], y=df['Volume'], name='Volume', marker_color=colors), row=3, col=1)
    
    fig.update_layout(
        height=600, template='plotly_dark',
        paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='#0f172a',
        xaxis_rangeslider_visible=False, showlegend=True,
        legend=dict(orientation="h", y=1.02), margin=dict(l=10, r=10, t=30, b=10)
    )
    
    return fig

# Stock Lists
STOCKS = {
    "Nifty 50": "^NSEI", "Bank Nifty": "^NSEBANK",
    "Reliance": "RELIANCE.NS", "TCS": "TCS.NS", "Infosys": "INFY.NS",
    "HDFC Bank": "HDFCBANK.NS", "ICICI Bank": "ICICIBANK.NS", "SBI": "SBIN.NS",
    "Tata Motors": "TATAMOTORS.NS", "Wipro": "WIPRO.NS", "HCL Tech": "HCLTECH.NS"
}

# Sample IPO Data
SAMPLE_IPOS = [
    {'name': 'Tech Solutions Ltd', 'sector': 'Technology', 'price_band': '₹450-475', 
     'gmp': 85, 'subscription': 45.5, 'expected_gain': 18.5, 'recommendation': 'APPLY ✅'},
    {'name': 'Green Energy Corp', 'sector': 'Energy', 'price_band': '₹280-295',
     'gmp': 35, 'subscription': 12.3, 'expected_gain': 12.0, 'recommendation': 'APPLY ✅'},
    {'name': 'PharmaCare India', 'sector': 'Healthcare', 'price_band': '₹520-545',
     'gmp': 120, 'subscription': 82.7, 'expected_gain': 25.5, 'recommendation': 'STRONG APPLY ✅✅'}
]

def main():
    apply_theme()
    
    # Sidebar
    with st.sidebar:
        st.markdown("## 📊 TradePro AI")
        st.markdown("*AI-Powered Trading Platform*")
        st.markdown("---")
        
        page = st.radio("Navigation", ["📊 Dashboard", "📈 Stock Prediction", "🕯️ Intraday", "🚀 IPO Analysis", "📋 Screener"])
        
        st.markdown("---")
        
        # Market Status
        tz = pytz.timezone('Asia/Kolkata')
        now = datetime.now(tz)
        is_open = now.replace(hour=9, minute=15) <= now <= now.replace(hour=15, minute=30) and now.weekday() < 5
        st.markdown(f"**{'🟢' if is_open else '🔴'} Market {'OPEN' if is_open else 'CLOSED'}**")
        st.markdown(f"⏰ {now.strftime('%H:%M:%S')} IST")
    
    # Main Content
    if "Dashboard" in page:
        render_dashboard()
    elif "Stock Prediction" in page:
        render_stock_prediction()
    elif "Intraday" in page:
        render_intraday()
    elif "IPO" in page:
        render_ipo()
    elif "Screener" in page:
        render_screener()

def render_dashboard():
    st.markdown("# 📊 Market Dashboard")
    st.markdown("*Real-time market overview with AI predictions*")
    
    col1, col2, col3, col4 = st.columns(4)
    
    nifty = get_stock_data("^NSEI", "5m", "1d")
    if nifty is not None and len(nifty) > 0:
        price = nifty['Close'].iloc[-1]
        change = price - nifty['Open'].iloc[0]
        pct = (change / nifty['Open'].iloc[0]) * 100
        col1.metric("Nifty 50", f"{price:,.0f}", f"{pct:+.2f}%")
        col3.metric("Sentiment", "BULLISH" if pct > 0 else "BEARISH")
    
    banknifty = get_stock_data("^NSEBANK", "5m", "1d")
    if banknifty is not None and len(banknifty) > 0:
        price = banknifty['Close'].iloc[-1]
        change = price - banknifty['Open'].iloc[0]
        pct = (change / banknifty['Open'].iloc[0]) * 100
        col2.metric("Bank Nifty", f"{price:,.0f}", f"{pct:+.2f}%")
    
    col4.metric("Volatility", "Normal")
    
    st.markdown("---")
    
    if nifty is not None:
        pred = predict_next_candle(nifty)
        
        chart_col, pred_col = st.columns([3, 1])
        
        with chart_col:
            st.markdown("### 📈 Nifty 50 Live")
            fig = create_chart(nifty, pred)
            st.plotly_chart(fig, use_container_width=True)
        
        with pred_col:
            st.markdown("### 🔮 AI Prediction")
            color = "#10b981" if pred['direction'] == 'BULLISH' else "#ef4444" if pred['direction'] == 'BEARISH' else "#94a3b8"
            st.markdown(f"""
            <div class="card">
                <h3 style="color: {color};">{'📈' if pred['direction'] == 'BULLISH' else '📉'} {pred['direction']}</h3>
                <p>Confidence: <b>{pred['confidence']:.0f}%</b></p>
                <p>Target: ₹{pred['predicted_ohlc']['close']:,.2f}</p>
            </div>
            """, unsafe_allow_html=True)

def render_stock_prediction():
    st.markdown("# 📈 Stock Price Prediction")
    
    col1, col2 = st.columns([1, 3])
    
    with col1:
        stock = st.selectbox("Select Stock", list(STOCKS.keys())[2:])
        ticker = STOCKS[stock]
        period = st.selectbox("Data Range", ["6mo", "1y", "2y"])
        predict = st.button("🔮 Predict", use_container_width=True)
    
    with col2:
        df = get_historical_data(ticker, period)
        
        if df is not None and len(df) > 30:
            current = df['Close'].iloc[-1]
            
            # Simple prediction using trend
            trend = (df['Close'].iloc[-1] / df['Close'].iloc[-30] - 1) * 100
            pred_6m = current * (1 + trend/100 * 2)
            pred_1y = current * (1 + trend/100 * 4)
            
            m1, m2, m3 = st.columns(3)
            m1.metric("Current", f"₹{current:,.2f}")
            m2.metric("6 Month Target", f"₹{pred_6m:,.2f}", f"{((pred_6m-current)/current)*100:+.1f}%")
            m3.metric("1 Year Target", f"₹{pred_1y:,.2f}", f"{((pred_1y-current)/current)*100:+.1f}%")
            
            # Chart
            fig = go.Figure()
            fig.add_trace(go.Scatter(x=df['Date'], y=df['Close'], name='Historical', line=dict(color='#3b82f6')))
            
            last_date = df['Date'].iloc[-1]
            fig.add_trace(go.Scatter(
                x=[last_date, last_date + pd.Timedelta(days=180), last_date + pd.Timedelta(days=365)],
                y=[current, pred_6m, pred_1y],
                name='Prediction', mode='lines+markers',
                line=dict(color='#00ffff', dash='dash'), marker=dict(size=10)
            ))
            
            fig.update_layout(height=400, template='plotly_dark', paper_bgcolor='rgba(0,0,0,0)')
            st.plotly_chart(fig, use_container_width=True)
        else:
            st.warning("Select a stock to view predictions")

def render_intraday():
    st.markdown("# 🕯️ Intraday Candle Prediction")
    
    col1, col2 = st.columns([1, 3])
    
    with col1:
        stock = st.selectbox("Stock", list(STOCKS.keys()))
        ticker = STOCKS[stock]
        interval = st.selectbox("Interval", ["1m", "5m", "15m", "30m"], index=1)
        auto = st.checkbox("Auto Refresh", value=False)
    
    with col2:
        df = get_stock_data(ticker, interval, "5d")
        
        if df is not None and len(df) > 10:
            pred = predict_next_candle(df)
            
            price = df['Close'].iloc[-1]
            prev = df['Close'].iloc[-2] if len(df) > 1 else price
            pct = ((price - prev) / prev) * 100
            
            m1, m2, m3, m4 = st.columns(4)
            m1.metric("Price", f"₹{price:,.2f}", f"{pct:+.2f}%")
            m2.metric("Prediction", pred['direction'])
            m3.metric("Confidence", f"{pred['confidence']:.0f}%")
            m4.metric("Target", f"₹{pred['predicted_ohlc']['close']:,.2f}")
            
            fig = create_chart(df, pred)
            st.plotly_chart(fig, use_container_width=True)
        
        if auto:
            import time
            time.sleep(10)
            st.rerun()

def render_ipo():
    st.markdown("# 🚀 IPO Analysis")
    st.markdown("*AI-powered IPO recommendations*")
    
    for ipo in SAMPLE_IPOS:
        col1, col2, col3 = st.columns([2, 1, 1])
        
        with col1:
            st.markdown(f"### {ipo['name']}")
            st.caption(f"{ipo['sector']} | {ipo['price_band']}")
        
        with col2:
            st.metric("GMP", f"₹{ipo['gmp']}")
            st.metric("Subscription", f"{ipo['subscription']:.1f}x")
        
        with col3:
            st.metric("Expected Gain", f"+{ipo['expected_gain']:.1f}%")
            if "STRONG" in ipo['recommendation']:
                st.success(ipo['recommendation'])
            else:
                st.info(ipo['recommendation'])
        
        st.divider()

def render_screener():
    st.markdown("# 📋 Stock Screener")
    
    filter_opt = st.selectbox("Filter", ["All Stocks", "RSI < 30 (Oversold)", "RSI > 70 (Overbought)"])
    
    results = []
    for name, ticker in list(STOCKS.items())[2:]:  # Skip indices
        df = get_historical_data(ticker, "3mo")
        if df is None or len(df) < 30:
            continue
        
        close = df['Close']
        rsi = calculate_rsi(close).iloc[-1]
        current = close.iloc[-1]
        change = ((current - close.iloc[-2]) / close.iloc[-2]) * 100
        
        # Filter
        if "< 30" in filter_opt and rsi >= 30:
            continue
        if "> 70" in filter_opt and rsi <= 70:
            continue
        
        results.append({
            'Stock': name,
            'Price': f"₹{current:,.2f}",
            'Change': f"{change:+.2f}%",
            'RSI': f"{rsi:.0f}",
            'Signal': "BUY" if rsi < 30 else "SELL" if rsi > 70 else "HOLD"
        })
    
    if results:
        st.dataframe(pd.DataFrame(results), use_container_width=True, hide_index=True)
    else:
        st.info("No stocks match the filter")

if __name__ == "__main__":
    main()
