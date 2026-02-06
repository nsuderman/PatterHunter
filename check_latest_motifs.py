import os
import pandas as pd
from sqlalchemy import create_engine, text
from dotenv import load_dotenv

# Load env vars
load_dotenv()

# Construct connection string (copied from motif_pattern_recognition.py)
conn_string = (
    f"postgresql://{os.environ.get('DB_USER')}:{os.environ.get('DB_PASSWORD')}@{os.environ.get('DB_HOST')}/{os.environ.get('DB_NAME', 'stock')}"
)

engine = create_engine(
    conn_string,
    connect_args={
        "options": f"-c search_path={os.environ.get('DB_SCHEMA', 'stock')}"
    }
)

def check_db():
    print(f"Connecting to DB...")
    try:
        with engine.connect() as conn:
            # 1. Check max discovered_at
            query_max_discovered = "SELECT MAX(discovered_at) as max_discovered FROM explosive_motifs"
            result = conn.execute(text(query_max_discovered)).fetchone()
            print(f"Latest 'discovered_at' in DB: {result[0]}")

            # 2. Check max end_date_a (latest market data date in a pattern)
            query_max_end_date = "SELECT MAX(end_date_a) as max_end_date FROM explosive_motifs"
            result_date = conn.execute(text(query_max_end_date)).fetchone()
            print(f"Latest 'end_date_a' (pattern end date) in DB: {result_date[0]}")

            # 3. Counts by month for discovered_at (when the script ran and found something)
            print("\n--- Motifs discovered by Month (discovered_at) ---")
            query_counts = """
                SELECT TO_CHAR(discovered_at, 'YYYY-MM') as month, COUNT(*) 
                FROM explosive_motifs 
                GROUP BY 1 
                ORDER BY 1 DESC
                LIMIT 6
            """
            df_counts = pd.read_sql(text(query_counts), conn)
            print(df_counts)

            # 4. Counts by month for end_date_a (when the pattern actually happened)
            print("\n--- Motifs by Pattern End Date (end_date_a) ---")
            query_counts_end = """
                SELECT TO_CHAR(end_date_a, 'YYYY-MM') as month, COUNT(*) 
                FROM explosive_motifs 
                GROUP BY 1 
                ORDER BY 1 DESC
                LIMIT 6
            """
            df_counts_end = pd.read_sql(text(query_counts_end), conn)
            print(df_counts_end)

            # 5. Check latest price date for AAPL
            print("\n--- Latest Price Data for AAPL ---")
            query_price = "SELECT MAX(date) FROM stock.prices_daily WHERE symbol = 'AAPL'"
            res_price = conn.execute(text(query_price)).fetchone()
            print(f"Latest AAPL price date: {res_price[0]}")
            
    except Exception as e:
        print(f"Error querying database: {e}")

if __name__ == "__main__":
    check_db()
