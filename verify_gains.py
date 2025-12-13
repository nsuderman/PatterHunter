import os
import pandas as pd
import numpy as np
from sqlalchemy import create_engine

# Assuming env vars are set
conn_string = f"postgresql://{os.environ.get('DB_USER')}:{os.environ.get('DB_PASSWORD')}@{os.environ.get('DB_HOST')}/{os.environ.get('DB_NAME', 'stock')}"
engine = create_engine(
    conn_string,
    connect_args={"options": f"-c search_path={os.environ.get('DB_SCHEMA', 'stock')}"},
)


def compute_future_gain(symbol, end_date, gain_days=30):
    # Fetch prices from end_date +1 to end_date + gain_days
    query = f"""
    SELECT date, adj_close as close
    FROM stock.prices_daily
    WHERE symbol = '{symbol}' AND date > '{end_date}'
    ORDER BY date
    LIMIT {gain_days}
    """
    df = pd.read_sql(query, engine)
    if len(df) < gain_days:
        print(f"Warning: Only {len(df)} days available for {symbol} after {end_date}")
    if len(df) < 2:
        return np.nan

    prices = df["close"].values
    log_prices = np.log(prices)
    returns = np.diff(log_prices)
    future_ret = np.sum(returns)
    gain = np.exp(future_ret) - 1
    return gain


# For CLDX
gain_a = compute_future_gain("CLDX", "2020-08-14")
print(f"CLDX future_30d_gain_a: {gain_a}")

# For SATS
gain_b = compute_future_gain("SATS", "2025-12-03")
print(f"SATS future_30d_gain_b: {gain_b}")
