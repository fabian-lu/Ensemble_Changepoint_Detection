import pandas as pd
import yfinance as yf
import os
import io
import requests

DATA_DIR = 'data'
os.makedirs(DATA_DIR, exist_ok=True)

def save_dataset(df, name):
    path = os.path.join(DATA_DIR, f"{name}.csv")
    df.to_csv(path)
    print(f"Saved {name} to {path} (Shape: {df.shape})")

def download_yfinance(ticker, name, start='1980-01-01'):
    print(f"Downloading {name} ({ticker})...")
    try:
        df = yf.download(ticker, start=start, progress=False)
        if df.empty:
            print(f"Warning: {name} is empty.")
        else:
            save_dataset(df, name)
    except Exception as e:
        print(f"Error downloading {name}: {e}")

def download_fred(series_id, name):
    print(f"Downloading {name} ({series_id})...")
    url = f"https://fred.stlouisfed.org/graph/fredgraph.csv?id={series_id}"
    try:
        df = pd.read_csv(url, index_col=0, parse_dates=True)
        save_dataset(df, name)
    except Exception as e:
        print(f"Error downloading {name}: {e}")

def download_nasa_temp():
    print("Downloading Global Temperature...")
    url = "https://data.giss.nasa.gov/gistemp/tabledata_v4/GLB.Ts+dSST.csv"
    try:
        # Skip the first row (header) and use the second row as header
        df = pd.read_csv(url, skiprows=1)
        save_dataset(df, "global_temperature")
    except Exception as e:
        print(f"Error downloading Global Temperature: {e}")

def download_mauna_loa():
    print("Downloading Mauna Loa CO2...")
    url = "https://scrippsco2.ucsd.edu/assets/data/atmospheric/stations/in_situ_co2/monthly/monthly_in_situ_co2_mlo.csv"
    try:
        # The file has many comment lines starting with "
        response = requests.get(url)
        content = response.text
        
        # Find the start of data (header line starts with "Yr")
        lines = content.split('\n')
        start_idx = 0
        for i, line in enumerate(lines):
            if line.startswith('  Yr'):
                start_idx = i
                break
        
        # Read from that line
        df = pd.read_csv(io.StringIO('\n'.join(lines[start_idx:])), sep=',')
        save_dataset(df, "mauna_loa_co2")
    except Exception as e:
        print(f"Error downloading Mauna Loa CO2: {e}")

def download_air_passengers():
    print("Downloading Air Passengers...")
    url = "https://raw.githubusercontent.com/jbrownlee/Datasets/master/airline-passengers.csv"
    try:
        df = pd.read_csv(url, index_col=0, parse_dates=True)
        save_dataset(df, "air_passengers")
    except Exception as e:
        print(f"Error downloading Air Passengers: {e}")

def main():
    # 1. Financial
    download_yfinance('^GSPC', 'sp500', start='1980-01-01')
    download_yfinance('BTC-USD', 'bitcoin', start='2014-01-01')
    download_yfinance('GC=F', 'gold', start='2000-01-01')

    # 2. Economics (FRED)
    download_fred('FEDFUNDS', 'us_interest_rates')
    download_fred('CPIAUCNS', 'us_cpi')
    download_fred('DCOILWTICO', 'brent_oil')
    download_fred('UNRATE', 'us_unemployment')

    # 3. Climate
    download_nasa_temp()
    download_mauna_loa()

    # 4. Mobility/Other
    download_air_passengers()

if __name__ == "__main__":
    main()
