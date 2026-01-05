import nbformat as nbf
import os

nb = nbf.v4.new_notebook()

# Title and Introduction
nb.cells.append(nbf.v4.new_markdown_cell("""
# Exploratory Data Analysis: Structural Breaks in Real-World Datasets

This notebook visualizes 10 diverse real-world time series datasets. Known structural breaks are marked with vertical lines and annotated with their historical reasons.
"""))

# Imports and Setup
nb.cells.append(nbf.v4.new_code_cell("""
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import os

# Set style
sns.set_theme(style="darkgrid")
plt.rcParams['figure.figsize'] = (15, 7)
"""))

# Define Known Breaks
nb.cells.append(nbf.v4.new_code_cell("""
known_breaks = {
    'sp500': [
        ('1987-10-19', 'Black Monday'),
        ('2000-03-24', 'Dot-com Bubble Burst'),
        ('2008-09-15', 'Lehman Brothers Collapse'),
        ('2020-02-20', 'COVID-19 Crash')
    ],
    'bitcoin': [
        ('2017-12-17', '2017 Peak / Futures'),
        ('2020-03-12', 'COVID-19 Liquidity Crash'),
        ('2021-05-19', 'China Mining Ban'),
        ('2022-11-11', 'FTX Collapse')
    ],
    'gold': [
        ('2011-09-06', 'Eurozone Crisis Peak'),
        ('2020-08-06', 'COVID-19 Safe Haven Peak')
    ],
    'us_interest_rates': [
        ('1979-10-06', 'Volcker Shock'),
        ('2008-12-16', 'ZIRP Implementation'),
        ('2022-03-17', 'Post-COVID Hiking Cycle')
    ],
    'us_cpi': [
        ('1973-10-01', 'Oil Crisis / Stagflation'),
        ('1982-01-01', 'End of Great Inflation'),
        ('2021-04-01', 'Supply Chain Inflation')
    ],
    'brent_oil': [
        ('2014-06-20', 'Shale Boom / Supply Glut'),
        ('2020-04-20', 'COVID-19 Demand Shock')
    ],
    'us_unemployment': [
        ('2020-04-01', 'COVID-19 Lockdowns')
    ],
    'global_temperature': [
        ('1975-01-01', 'Modern Warming Trend Acceleration')
    ],
    'mauna_loa_co2': [
        # Trend is continuous, but we can mark the start
        ('1958-03-01', 'Start of Record')
    ],
    'air_passengers': [
        # Seasonal pattern is the main feature
    ]
}
"""))

# Plotting Function
nb.cells.append(nbf.v4.new_code_cell("""
def plot_dataset(name, df, value_col, date_col=None, title=None):
    plt.figure(figsize=(15, 7))
    
    # Handle Date Index vs Column
    if date_col:
        x = pd.to_datetime(df[date_col])
        y = df[value_col]
    else:
        x = df.index
        y = df[value_col]
        
    plt.plot(x, y, label=name, linewidth=1.5)
    
    # Plot Breaks
    if name in known_breaks:
        for date, reason in known_breaks[name]:
            try:
                break_date = pd.to_datetime(date)
                # Only plot if within range
                if x.min() <= break_date <= x.max():
                    plt.axvline(break_date, color='red', linestyle='--', alpha=0.7)
                    # Add text annotation
                    y_range = y.max() - y.min()
                    plt.text(break_date, y.max() - y_range*0.05, f' {reason}', 
                             rotation=90, verticalalignment='top', fontsize=10, color='darkred')
            except Exception as e:
                print(f"Could not plot break {date}: {e}")
                
    plt.title(title if title else f"{name} Time Series with Structural Breaks", fontsize=16)
    plt.xlabel("Date", fontsize=12)
    plt.ylabel("Value", fontsize=12)
    plt.legend()
    plt.tight_layout()
    plt.show()
"""))

# 1. S&P 500
nb.cells.append(nbf.v4.new_code_cell("""
# Load S&P 500
# yfinance CSVs often have a multi-row header. 
# We'll read it carefully. 
# Based on inspection: Line 0 is col names, Line 1 is Ticker, Line 2 is Date header...
# Let's try reading with header=0 and cleaning up.
df_sp500 = pd.read_csv('sp500.csv', index_col=0, parse_dates=True)
# The first few rows might be metadata 'Ticker', 'Date' etc if not parsed correctly.
# Let's inspect and clean.
# Actually, yfinance to_csv usually keeps the multi-index header structure.
# Let's try reloading with skiprows if needed.
# If the file starts with:
# Price,Close...
# Ticker,^GSPC...
# Date,,...
# 1980-01-02...
# Then row 0 is names. Row 1, 2 are metadata.
df_sp500 = pd.read_csv('sp500.csv', header=0, index_col=0, parse_dates=True)
# Drop the first two rows which are Ticker and empty Date line
df_sp500 = df_sp500.iloc[2:]
# Convert to float
df_sp500['Close'] = pd.to_numeric(df_sp500['Close'])
df_sp500.index = pd.to_datetime(df_sp500.index)

plot_dataset('sp500', df_sp500, 'Close', title="S&P 500 Index")
"""))

# 2. Bitcoin
nb.cells.append(nbf.v4.new_code_cell("""
# Load Bitcoin
df_btc = pd.read_csv('bitcoin.csv', header=0, index_col=0, parse_dates=True)
df_btc = df_btc.iloc[2:] # Skip metadata rows
df_btc['Close'] = pd.to_numeric(df_btc['Close'])
df_btc.index = pd.to_datetime(df_btc.index)

plot_dataset('bitcoin', df_btc, 'Close', title="Bitcoin Price (USD)")
"""))

# 3. Gold
nb.cells.append(nbf.v4.new_code_cell("""
# Load Gold
df_gold = pd.read_csv('gold.csv', header=0, index_col=0, parse_dates=True)
df_gold = df_gold.iloc[2:] # Skip metadata rows
df_gold['Close'] = pd.to_numeric(df_gold['Close'])
df_gold.index = pd.to_datetime(df_gold.index)

plot_dataset('gold', df_gold, 'Close', title="Gold Futures Price")
"""))

# 4. US Interest Rates
nb.cells.append(nbf.v4.new_code_cell("""
# Load Interest Rates
# FRED CSVs are usually clean: date index, value column
df_rates = pd.read_csv('us_interest_rates.csv', index_col=0, parse_dates=True)
# The column name is FEDFUNDS
plot_dataset('us_interest_rates', df_rates, 'FEDFUNDS', title="Effective Federal Funds Rate")
"""))

# 5. US CPI
nb.cells.append(nbf.v4.new_code_cell("""
# Load CPI
df_cpi = pd.read_csv('us_cpi.csv', index_col=0, parse_dates=True)
plot_dataset('us_cpi', df_cpi, 'CPIAUCNS', title="US Consumer Price Index")
"""))

# 6. Brent Oil
nb.cells.append(nbf.v4.new_code_cell("""
# Load Brent Oil
df_oil = pd.read_csv('brent_oil.csv', index_col=0, parse_dates=True)
# FRED uses '.' for missing values sometimes
df_oil = df_oil[df_oil['DCOILWTICO'] != '.']
df_oil['DCOILWTICO'] = pd.to_numeric(df_oil['DCOILWTICO'])
plot_dataset('brent_oil', df_oil, 'DCOILWTICO', title="Brent Oil Prices")
"""))

# 7. US Unemployment
nb.cells.append(nbf.v4.new_code_cell("""
# Load Unemployment
df_unemp = pd.read_csv('us_unemployment.csv', index_col=0, parse_dates=True)
plot_dataset('us_unemployment', df_unemp, 'UNRATE', title="US Unemployment Rate")
"""))

# 8. Global Temperature
nb.cells.append(nbf.v4.new_code_cell("""
# Load Global Temperature
# Has an index column from save_dataset
df_temp = pd.read_csv('global_temperature.csv', index_col=0)
# 'Year' is a column. 'J-D' is the annual mean.
# Values might be strings if '***' is present, but usually GISS uses numbers or specific flags.
# Let's plot 'J-D' (Jan-Dec mean) against 'Year'
# Convert J-D to numeric, coercing errors
df_temp['J-D'] = pd.to_numeric(df_temp['J-D'], errors='coerce')
# Create a date for plotting (Year-01-01)
df_temp['Date'] = pd.to_datetime(df_temp['Year'].astype(str) + '-01-01')

plot_dataset('global_temperature', df_temp, 'J-D', date_col='Date', title="Global Land-Ocean Temperature Index (Anomalies)")
"""))

# 9. Mauna Loa CO2
nb.cells.append(nbf.v4.new_code_cell("""
# Load Mauna Loa CO2
df_co2 = pd.read_csv('mauna_loa_co2.csv', index_col=0)
# Columns are likely: Yr, Mn, Date, Date1, CO2, ...
# Let's combine Yr and Mn to make a date, or use one of the Date columns if clean.
# The file from Scripps usually has '  Yr', ' Mn', '    Date', '      Date', '     CO2', ...
# Column names might have spaces.
df_co2.columns = [c.strip() for c in df_co2.columns]
# Create date index
df_co2['Date'] = pd.to_datetime(df_co2[['Yr', 'Mn']].assign(DAY=1))
# CO2 column
# -99.99 is usually missing
df_co2 = df_co2[df_co2['CO2'] > 0]

plot_dataset('mauna_loa_co2', df_co2, 'CO2', date_col='Date', title="Mauna Loa Atmospheric CO2")
"""))

# 10. Air Passengers
nb.cells.append(nbf.v4.new_code_cell("""
# Load Air Passengers
df_air = pd.read_csv('air_passengers.csv', index_col=0, parse_dates=True)
# Column is usually 'Passengers' or similar.
col_name = df_air.columns[0]
plot_dataset('air_passengers', df_air, col_name, title="Monthly Air Passengers")
"""))

with open('data/eda.ipynb', 'w') as f:
    nbf.write(nb, f)

print("Created data/eda.ipynb")
