# Real-World Datasets for Structural Break Analysis

This directory contains 10 diverse real-world time series datasets with known structural breaks, collected for evaluating the LLM-Augmented Changepoint Detection framework.

## 1. Financial Markets

### **S&P 500 (`sp500.csv`)**
*   **Source**: Yahoo Finance (`^GSPC`)
*   **Description**: Daily closing prices of the S&P 500 index (1980-Present).
*   **Known Breaks & Evidence**:
    *   **Oct 19, 1987 ("Black Monday")**: Massive crash.
        *   *Evidence*: [Federal Reserve History - Stock Market Crash of 1987](https://www.federalreservehistory.org/essays/stock-market-crash-of-1987)
    *   **Mar 2000 (Dot-com Bubble)**: Peak and subsequent decline.
        *   *Evidence*: [Britannica - Dot-com bubble](https://www.britannica.com/event/dot-com-bubble)
    *   **Sep 2008 (Lehman Brothers)**: Global Financial Crisis volatility.
        *   *Evidence*: [Investopedia - The Collapse of Lehman Brothers](https://www.investopedia.com/articles/economics/09/lehman-brothers-collapse.asp)
    *   **Mar 2020 (COVID-19)**: Pandemic-induced crash.
        *   *Evidence*: [NCBI - Financial markets and COVID-19](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC7306639/)

### **Bitcoin (`bitcoin.csv`)**
*   **Source**: Yahoo Finance (`BTC-USD`)
*   **Description**: Daily Bitcoin prices (2014-Present).
*   **Known Breaks & Evidence**:
    *   **Dec 2017**: End of 2017 bull run / CME Futures launch.
        *   *Evidence*: [CNBC - Bitcoin futures launch](https://www.cnbc.com/2017/12/17/worlds-largest-futures-exchange-set-to-launch-bitcoin-futures-sunday-night.html)
    *   **May 2021**: China Mining Ban.
        *   *Evidence*: [Reuters - China bans crypto mining](https://www.reuters.com/technology/chinese-financial-payment-bodies-barred-cryptocurrency-business-2021-05-18/)
    *   **Nov 2022**: FTX Collapse.
        *   *Evidence*: [NY Times - The Collapse of FTX](https://www.nytimes.com/2022/11/09/business/ftx-binance.html)

### **Gold (`gold.csv`)**
*   **Source**: Yahoo Finance (`GC=F`)
*   **Description**: Daily Gold futures prices.
*   **Known Breaks & Evidence**:
    *   **Aug 2011**: Peak during Eurozone crisis.
        *   *Evidence*: [BBC - Gold hits record high](https://www.bbc.com/news/business-14614066)
    *   **Aug 2020**: New all-time high during COVID uncertainty.
        *   *Evidence*: [Bloomberg - Gold hits record](https://www.bloomberg.com/news/articles/2020-07-26/gold-surges-to-record-as-dollar-sinks-on-concern-over-economy)

## 2. Economics

### **US Interest Rates (`us_interest_rates.csv`)**
*   **Source**: FRED (`FEDFUNDS`)
*   **Description**: Effective Federal Funds Rate (Monthly).
*   **Known Breaks & Evidence**:
    *   **1979-1982 ("Volcker Shock")**: Aggressive hiking to fight inflation.
        *   *Evidence*: [Federal Reserve History - Volcker's Anti-Inflation](https://www.federalreservehistory.org/essays/anti-inflation-measures)
    *   **Dec 2008 (ZIRP)**: Rates hit zero post-crisis.
        *   *Evidence*: [Federal Reserve - FOMC Statement Dec 2008](https://www.federalreserve.gov/newsevents/pressreleases/monetary20081216b.htm)
    *   **Mar 2022**: Start of 2022 hiking cycle.
        *   *Evidence*: [CNBC - Fed raises rates](https://www.cnbc.com/2022/03/16/federal-reserve-meeting-results-march-2022.html)

### **US CPI (`us_cpi.csv`)**
*   **Source**: FRED (`CPIAUCNS`)
*   **Description**: Consumer Price Index for All Urban Consumers (Monthly).
*   **Known Breaks & Evidence**:
    *   **1973 (Oil Crisis)**: Inflation spike.
        *   *Evidence*: [Federal Reserve History - The Great Inflation](https://www.federalreservehistory.org/essays/great-inflation)
    *   **2021 (Post-COVID)**: Supply chain inflation surge.
        *   *Evidence*: [BLS - CPI 2021 Summary](https://www.bls.gov/opub/ted/2022/consumer-prices-up-7-0-percent-over-year-ended-december-2021.htm)

### **Brent Oil Prices (`brent_oil.csv`)**
*   **Source**: FRED (`DCOILWTICO` - WTI used as proxy/benchmark)
*   **Description**: Daily Oil Prices.
*   **Known Breaks & Evidence**:
    *   **2014**: Price collapse due to shale boom/OPEC decision.
        *   *Evidence*: [World Bank - The 2014 Oil Price Slump](https://www.worldbank.org/en/topic/commoditymarkets/publication/the-2014-oil-price-slump-seven-years-on)
    *   **Apr 2020**: Negative oil prices (WTI) / Crash.
        *   *Evidence*: [BBC - US oil prices turn negative](https://www.bbc.com/news/business-52350082)

### **US Unemployment (`us_unemployment.csv`)**
*   **Source**: FRED (`UNRATE`)
*   **Description**: Unemployment Rate (Monthly).
*   **Known Breaks & Evidence**:
    *   **Apr 2020**: Historic spike to 14.7% due to lockdowns.
        *   *Evidence*: [BLS - Employment Situation April 2020](https://www.bls.gov/news.release/archives/empsit_05082020.htm)

## 3. Climate

### **Global Temperature (`global_temperature.csv`)**
*   **Source**: NASA GISS
*   **Description**: Global Land-Ocean Temperature Index.
*   **Known Breaks & Evidence**:
    *   **~1975**: Start of rapid modern warming trend.
        *   *Evidence*: [NASA Earth Observatory - World of Change](https://earthobservatory.nasa.gov/world-of-change/global-temperatures)

### **Mauna Loa CO2 (`mauna_loa_co2.csv`)**
*   **Source**: Scripps CO2 Program
*   **Description**: Monthly atmospheric CO2 concentrations.
*   **Known Breaks & Evidence**:
    *   **Seasonal**: Annual biological cycle (Natural break).
    *   **Trend**: Continuous acceleration (Keeling Curve).
        *   *Evidence*: [Scripps - The Keeling Curve](https://keelingcurve.ucsd.edu/)

## 4. Mobility

### **Air Passengers (`air_passengers.csv`)**
*   **Source**: Box-Jenkins / Kaggle
*   **Description**: Monthly international airline passengers (1949-1960).
*   **Known Breaks & Evidence**:
    *   **Trend/Seasonality**: Classic example of multiplicative seasonality.
        *   *Evidence*: [Textbook - Time Series Analysis (Box & Jenkins)](https://en.wikipedia.org/wiki/Box%E2%80%93Jenkins_method)
