import datetime as dt
import numpy as np
import pandas as pd
import yfinance as yf
from flask import Flask, render_template, request, jsonify
from flask_caching import Cache
from scipy.stats import norm # NEW: Import the normal distribution function

# ------------ Create the Flask App & Configure Cache ------------
app = Flask(__name__)
config = {
    "DEBUG": True,
    "CACHE_TYPE": "SimpleCache",
    "CACHE_DEFAULT_TIMEOUT": 300
}
app.config.from_mapping(config)
cache = Cache(app)

# ------------ List of Stocks for Market Overview ------------
MARKET_TICKERS = [
    'AAPL', 'MSFT', 'GOOGL', 'AMZN', 'NVDA', 'TSLA', 'META', 'BRK-B', 'JPM', 'JNJ',
    'V', 'PG', 'UNH', 'HD', 'MA', 'BAC', 'PFE', 'DIS', 'KO', 'CSCO', 'INTC',
    'CRM', 'NFLX', 'ADBE', 'PYPL', 'MCD', 'NKE', 'WMT', 'PEP', 'BA', 'CAT', 'GS',
    'IBM', 'UBER', 'SBUX', 'T', 'F', 'GE', 'GM', 'AMD', 'QCOM', 'ORCL', 'XOM',
    'CVX', 'MRK', 'LLY', 'COST', 'TGT', 'SPY', 'QQQ'
]

# ------------ Helper Functions ------------
def get_data(ticker):
    stock = yf.Ticker(ticker)
    try:
        info = stock.info
        current_price = info.get('currentPrice') or info.get('regularMarketPrice')
        if not current_price: return None, None
        hist = stock.history(period="1y")
        if hist.empty: return current_price, None
        return current_price, hist
    except Exception:
        return None, None

def calculate_volatility(historical_data):
    log_returns = np.log(historical_data['Close'] / historical_data['Close'].shift(1))
    log_returns = log_returns.dropna()
    daily_volatility = log_returns.std()
    annual_volatility = daily_volatility * np.sqrt(252)
    return annual_volatility

def black_scholes_price(S, K, T, r, sigma, option_type="call"):
    if pd.isna(sigma): return 0.0
    d1 = (np.log(S / K) + (r + 0.5 * sigma ** 2) * T) / (sigma * np.sqrt(T))
    d2 = d1 - sigma * np.sqrt(T)
    if option_type == "call":
        price = (S * norm.cdf(d1) - K * np.exp(-r * T) * norm.cdf(d2))
    elif option_type == "put":
        price = (K * np.exp(-r * T) * norm.cdf(-d2) - S * norm.cdf(-d1))
    else: return None
    return price

# ------------ App Routes ------------
@app.route('/', methods=['GET', 'POST'])
def home():
    if request.method == 'POST':
        ticker = request.form['ticker'].upper()
        strike_price_k = float(request.form['strike_price'])
        expiration_date_str = request.form['expiration_date']
        risk_free_rate_r = float(request.form['risk_free_rate']) / 100
        stock_price_s, hist_data = get_data(ticker)
        if stock_price_s is None:
            return render_template('index.html', nav_active='calculator', error=f"Could not fetch data for ticker: {ticker}.")
        exp_date = dt.datetime.strptime(expiration_date_str, '%Y-%m-%d').date()
        today = dt.date.today()
        time_to_expiration_t = (exp_date - today).days / 365.0
        if time_to_expiration_t <= 0:
            return render_template('index.html', nav_active='calculator', error="The expiration date must be in the future.")
        volatility_sigma = calculate_volatility(hist_data)
        if volatility_sigma is None or np.isnan(volatility_sigma):
             return render_template('index.html', nav_active='calculator', error=f"Could not calculate volatility for {ticker}.")
        call_price = black_scholes_price(stock_price_s, strike_price_k, time_to_expiration_t, risk_free_rate_r, volatility_sigma, "call")
        put_price = black_scholes_price(stock_price_s, strike_price_k, time_to_expiration_t, risk_free_rate_r, volatility_sigma, "put")
        hist_data_clean = hist_data.dropna()
        chart_labels = hist_data_clean.index.strftime('%Y-%m-%d').tolist()
        chart_data = [round(price, 2) for price in hist_data_clean['Close'].tolist()]
        results = {
            "ticker": ticker, "stock_price": f"${stock_price_s:,.2f}", "strike_price": f"${strike_price_k:,.2f}",
            "expiration_date": expiration_date_str, "risk_free_rate": f"{risk_free_rate_r*100:.2f}%",
            "volatility": f"{volatility_sigma:.2%}", "time_to_expiration": f"{time_to_expiration_t * 365:.0f} days ({time_to_expiration_t:.3f} years)",
            "call_price": f"${call_price:,.2f}", "put_price": f"${put_price:,.2f}",
            "chart_labels": chart_labels, "chart_data": chart_data
        }
        return render_template('index.html', nav_active='calculator', results=results)

    return render_template('index.html', nav_active='calculator')


@app.route('/market')
def market_overview():
    return render_template('market.html', nav_active='market')


@app.route('/api/market-data')
@cache.cached(timeout=300)
def market_data_api():
    print("--- FETCHING FRESH DATA FROM YFINANCE API (Reverted) ---")
    market_data = []
    for ticker_symbol in MARKET_TICKERS:
        try:
            ticker = yf.Ticker(ticker_symbol)
            info = ticker.info
            current_price = info.get('currentPrice') or info.get('regularMarketPrice')
            previous_close = info.get('previousClose')
            if not all([current_price, previous_close]):
                continue
            change = current_price - previous_close
            percent_change = (change / previous_close) * 100
            hist = ticker.history(period="7d")
            if hist.empty:
                continue
            sparkline_data = hist['Close'].dropna().tolist()
            market_data.append({
                'symbol': ticker_symbol, 'name': info.get('shortName', ticker_symbol),
                'price': current_price, 'change': change, 'percent_change': percent_change,
                'status': 'positive' if change >= 0 else 'negative',
                'sparkline': sparkline_data
            })
        except Exception as e:
            print(f"Failed to fetch data for {ticker_symbol}: {e}")
            continue
            
    if not market_data:
        return jsonify({'error': 'Could not fetch data for any tickers.'}), 500
    return jsonify(market_data)

if __name__ == '__main__':
    app.run(debug=True)