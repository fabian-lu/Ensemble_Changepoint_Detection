# Recommended Real-World Datasets for Structural Break Evaluation

This document lists recommended real-world datasets with known structural breaks, categorized by domain. These datasets are suitable for evaluating the "LLM-Augmented Changepoint Detection" framework because they have clear, historically verifiable "ground truth" events.

## 1. Financial Markets

### **S&P 500 Index (Historical Daily Data)**
*   **Description**: The Standard & Poor's 500, a stock market index tracking the stock performance of 500 large companies listed on stock exchanges in the United States.
*   **Availability**: Yahoo Finance.
*   **Link**: [Yahoo Finance S&P 500 History](https://finance.yahoo.com/quote/%5EGSPC/history) (Use "Download" button or `yfinance` Python library).
*   **Known Structural Breaks**:
    *   **Oct 19, 1987**: "Black Monday" crash (Market microstructure change).
    *   **Mar 2000**: Dot-com bubble burst (Regime shift in tech valuation).
    *   **Sep 2008**: Lehman Brothers bankruptcy / Global Financial Crisis (Volatility regime shift).
    *   **Mar 2020**: COVID-19 Pandemic crash (External shock).

### **Bitcoin (BTC-USD)**
*   **Description**: Daily price of Bitcoin.
*   **Availability**: Yahoo Finance.
*   **Link**: [Yahoo Finance Bitcoin History](https://finance.yahoo.com/quote/BTC-USD/history) (Use "Download" button).
*   **Known Structural Breaks**:
    *   **Dec 2017**: End of first major bull run / Futures launch.
    *   **Mar 2020**: COVID-19 liquidity crash.
    *   **May 2021**: China mining ban (Hashrate and price drop).
    *   **Nov 2022**: FTX Collapse (Trust/Volatility shock).

### **US Interest Rates (Federal Funds Rate)**
*   **Description**: The interest rate at which depository institutions trade federal funds (balances held at Federal Reserve Banks) with each other overnight.
*   **Availability**: FRED (Federal Reserve Economic Data).
*   **Link**: [FRED - Federal Funds Effective Rate (FEDFUNDS)](https://fred.stlouisfed.org/series/FEDFUNDS) (Click "Download" -> CSV).
*   **Known Structural Breaks**:
    *   **1979-1982**: "Volcker Shock" (Monetary policy regime change to fight inflation).
    *   **Dec 2008**: ZIRP (Zero Interest Rate Policy) implementation.
    *   **Mar 2022**: Start of aggressive hiking cycle post-COVID.

## 2. Climate & Environment

### **Global Land-Ocean Temperature Index**
*   **Description**: Global surface temperature anomalies.
*   **Availability**: NASA GISS.
*   **Link**: [NASA GISS Surface Temperature Analysis](https://data.giss.nasa.gov/gistemp/) (Scroll to "Tables of Global and Hemispheric Monthly Means" -> "Global-mean monthly, seasonal, and annual means" CSV).
*   **Known Structural Breaks**:
    *   **~1975**: Start of modern rapid warming trend (Acceleration break).
    *   **~1940-1970**: Mid-century cooling/stagnation (Aerosol masking effect).

### **Mauna Loa CO2 Record (Keeling Curve)**
*   **Description**: Monthly atmospheric CO2 concentrations.
*   **Availability**: Scripps CO2 Program.
*   **Link**: [Scripps CO2 Program - Mauna Loa Data](https://scrippsco2.ucsd.edu/data/atmospheric_co2/primary_mlo_co2_record.html) (Download "monthly_in_situ_co2_mlo.csv").
*   **Known Structural Breaks**:
    *   **Seasonal**: Annual cycle (Natural biological break, predictable).
    *   **Trend**: Steady acceleration, but look for "flattening" attempts (e.g., COVID-19 emissions drop in early 2020 - though atmospheric impact was minimal, emissions data shows it).

## 3. Economics

### **US CPI (Consumer Price Index)**
*   **Description**: Measure of the average change over time in the prices paid by urban consumers for a market basket of consumer goods and services.
*   **Availability**: FRED.
*   **Link**: [FRED - CPIAUCNS](https://fred.stlouisfed.org/series/CPIAUCNS) (Click "Download" -> CSV).
*   **Known Structural Breaks**:
    *   **1973**: Oil Crisis / Stagflation onset.
    *   **1982**: End of Great Inflation (Volcker disinflation).
    *   **2021**: Post-COVID Inflation surge (Supply chain shocks).

### **UK GDP (Gross Domestic Product)**
*   **Description**: Monthly or Quarterly economic output.
*   **Availability**: ONS (Office for National Statistics).
*   **Link**: [ONS - Monthly Gross Domestic Product: Time Series](https://www.ons.gov.uk/economy/grossdomesticproductgdp/datasets/monthlygrossdomesticproductbygrossvalueadded) (Download latest dataset).
*   **Known Structural Breaks**:
    *   **2008 Q2**: Financial Crisis recession.
    *   **2020 Q2**: Historic 20% drop due to COVID-19 lockdown.

## 4. Mobility & Traffic

### **UK Traffic Volume (Department for Transport)**
*   **Description**: Daily traffic flow on major roads.
*   **Availability**: UK Gov Open Data.
*   **Link**: [GOV.UK - Transport use during the coronavirus (COVID-19) pandemic](https://www.gov.uk/government/statistics/transport-use-during-the-coronavirus-covid-19-pandemic) (Download "Transport use during the coronavirus (COVID-19) pandemic: dataset").
*   **Known Structural Breaks**:
    *   **Mar 23, 2020**: UK National Lockdown 1 (Traffic plummeted ~70%).
    *   **Apr 12, 2021**: "Step 2" reopening (Significant recovery).

### **Air Passengers (Classic Box-Jenkins)**
*   **Description**: Monthly totals of international airline passengers (1949-1960).
*   **Availability**: Kaggle / Rdatasets.
*   **Link**: [Kaggle - Air Passengers Dataset](https://www.kaggle.com/datasets/rakannimer/air-passengers) (Download `AirPassengers.csv`).
*   **Known Structural Breaks**:
    *   **Trend/Seasonality**: Multiplicative seasonality with exponential trend.
    *   **Note**: While "classic", it's good for testing seasonality handling.

## 5. Web & Social Trends

### **Google Trends: "Flu" or "Influenza"**
*   **Description**: Search interest over time.
*   **Availability**: Google Trends.
*   **Link**: [Google Trends - "Flu"](https://trends.google.com/trends/explore?date=all&q=flu) (Click "Download" icon in top right of chart).
*   **Known Structural Breaks**:
    *   **2009**: H1N1 Swine Flu pandemic (Off-season spike).
    *   **Mar 2020**: COVID-19 confusion (Spike in symptoms search).

## 6. Benchmark Collections

### **The Turing Change Point Dataset (TCPD)**
*   **Source**: arXiv:2003.06222 (van den Burg & Williams).
*   **Description**: A curated collection of 37 real-world time series specifically for evaluating changepoint algorithms.
*   **Domains**: Finance, Economics, Meteorology, etc.
*   **Ground Truth**: Annotated by human experts.
*   **Link**: [GitHub - alan-turing-institute/TCPD](https://github.com/alan-turing-institute/TCPD) (Follow instructions or use `make` to download).
*   **Recommendation**: This is the "Gold Standard" for rigorous statistical evaluation.

## Summary of Recommendations
For your evaluation notebooks, I recommend starting with:
1.  **S&P 500** (Finance, Volatility/Trend breaks)
2.  **Global Temperature** (Climate, Trend acceleration)
3.  **UK Traffic 2020** (Mobility, Massive mean shift)
4.  **US CPI** (Economics, Regime shift)
5.  **Google Trends "Flu"** (Social, Seasonality disruption)

These 5 cover diverse domains and break types (Mean shift, Trend change, Volatility change, Seasonality change).
