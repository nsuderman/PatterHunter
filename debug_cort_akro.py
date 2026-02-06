import os
import pandas as pd
from sqlalchemy import create_engine, text
from dotenv import load_dotenv
import numpy as np

load_dotenv()

conn_string = (
    f"postgresql://{os.environ.get('DB_USER')}:{os.environ.get('DB_PASSWORD')}@{os.environ.get('DB_HOST')}/{os.environ.get('DB_NAME', 'stock')}"
)
engine = create_engine(conn_string, connect_args={"options": f"-c search_path={os.environ.get('DB_SCHEMA', 'stock')}"})

def debug_match():
    print("Searching for CORT <-> AKRO matches in explosive_motifs...")
    
    # 1. Find the match record
    query = """
        SELECT * 
        FROM explosive_motifs 
        WHERE (symbol_a = 'CORT' AND symbol_b = 'AKRO') 
           OR (symbol_a = 'AKRO' AND symbol_b = 'CORT')
        LIMIT 5
    """
    with engine.connect() as conn:
        df = pd.read_sql(text(query), conn)
    
    if df.empty:
        print("No match found in DB for CORT-AKRO. Checking raw AKRO explosive patterns...")
        # Fallback: check if AKRO is even considered an explosive motif source
        # We need to manually calculate gain for AKRO from prices to see if any period was > 35%
        check_akro_prices()
        return

    print("Found Matches:")
    print(df[['symbol_a', 'end_date_a', 'symbol_b', 'end_date_b', 'future_30d_gain_b', 'future_30d_gain_a']])
    
    # Pick the first one where AKRO is the historical match (B if A is Live CORT)
    # Assuming CORT is recent, so CORT is likely A.
    row = df.iloc[0]
    
    if row['symbol_b'] == 'AKRO':
        akro_end_date = row['end_date_b']
        calc_gain = row['future_30d_gain_b']
        window = row['window_b_days']
        start_date = row['start_date_b']
    else:
        akro_end_date = row['end_date_a']
        calc_gain = row['future_30d_gain_a']
        window = row['window_a_days']
        start_date = row['start_date_a']
        
    print(f"\nAnalyzing AKRO Pattern:")
    print(f"  Pattern Window: {start_date} to {akro_end_date}")
    print(f"  System Calculated Gain (30d): {calc_gain:.4f} ({(calc_gain*100):.2f}%)")
    
    # 2. Pull Prices to Verify
    check_akro_prices(str(akro_end_date))

    # 3. Check CORT (Live) recent performance
    print("\nAnalyzing CORT (Live Candidate) Post-Pattern Performance:")
    print(f"  Pattern Match Date: {row['end_date_b']}")
    check_cort_recent(str(row['end_date_b']))

def check_cort_recent(match_date_str):
    print(f"\nFetching CORT prices since {match_date_str}...")
    query = f"""
        SELECT date, adj_close 
        FROM stock.prices_daily 
        WHERE symbol = 'CORT' AND date >= '{match_date_str}'::date - INTERVAL '5 days'
        ORDER BY date ASC
    """
    with engine.connect() as conn:
        prices = pd.read_sql(text(query), conn)
        
    if prices.empty:
        print("No prices found for CORT.")
        return

    print(prices)
    
    # Calculate performance since match
    try:
        match_idx = prices[prices['date'] == pd.Timestamp(match_date_str).date()].index[0]
        match_price = prices.iloc[match_idx]['adj_close']
        latest_price = prices.iloc[-1]['adj_close']
        latest_date = prices.iloc[-1]['date']
        
        diff = (latest_price - match_price) / match_price
        print(f"\n  Price at Match ({match_date_str}): {match_price}")
        print(f"  Latest Price   ({latest_date}): {latest_price}")
        print(f"  Change since Match: {diff:.2%} ({'Trending DOWN' if diff < 0 else 'Trending UP'})")
        
    except IndexError:
        print(f"  Match date {match_date_str} not in recent data.")

def check_akro_prices(end_date_str=None):
    print("\nFetching AKRO prices...")
    
    date_filter = ""
    if end_date_str:
        # Get data around that time: 60 days before (pattern) + 60 days after (gain)
        date_filter = f"AND date >= '{end_date_str}'::date - INTERVAL '60 days' AND date <= '{end_date_str}'::date + INTERVAL '60 days'"
    else:
        date_filter = "AND date >= '2020-01-01'"

    query = f"""
        SELECT date, adj_close 
        FROM stock.prices_daily 
        WHERE symbol = 'AKRO' {date_filter}
        ORDER BY date ASC
    """
    
    with engine.connect() as conn:
        prices = pd.read_sql(text(query), conn)
        
    if prices.empty:
        print("No prices found for AKRO.")
        return

    if end_date_str:
        # Verify the calculation
        # Find index of end_date
        end_date = pd.Timestamp(end_date_str).date()
        try:
            # Locate the pattern end date
            end_idx = prices[prices['date'] == end_date].index[0]
            end_price = prices.iloc[end_idx]['adj_close']
            
            print(f"  Price on End Date ({end_date}): {end_price}")
            
            # Check 30 days later (approx 21 trading days? Or 30 calendar days? Code uses 30 trading days i.e. array indices)
            # Code: returns[end_idx + 1 : end_idx + 30 + 1]
            # So it sums 30 daily returns immediately following end_idx.
            # This effectively compares Price[end_idx + 30] vs Price[end_idx]
            
            if end_idx + 30 < len(prices):
                future_price = prices.iloc[end_idx + 30]['adj_close']
                future_date = prices.iloc[end_idx + 30]['date']
                
                # Simple return calc
                actual_gain = (future_price - end_price) / end_price
                print(f"  Price 30 trading days later ({future_date}): {future_price}")
                print(f"  Manual Verification Gain: {actual_gain:.4f} ({(actual_gain*100):.2f}%)")
                
                # Print the daily prices in between to see 'trending down'
                print("\n  Price Trace (Next 30 Days):")
                print(prices.iloc[end_idx:end_idx+31])
            else:
                print("  Not enough data for manual verification.")
                
        except IndexError:
            print(f"  End date {end_date} not found in price history.")
    else:
        print("Dumping recent AKRO prices to spot check...")
        print(prices.tail(20))

if __name__ == "__main__":
    debug_match()
