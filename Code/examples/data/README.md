# Historical Time Series Evaluation Data

This dataset contains 6 time series reconstructed from well-documented historical events with known structural breaks.

## Data Source
The data is based on publicly documented historical events and their actual magnitudes of change, as reported in financial news and official sources. While not the original raw data, the series preserve the statistical characteristics and timing of the actual structural breaks.

## Events Included

### DEXSZUS: Swiss Francs to U.S. Dollar Spot Exchange Rate
- **Event**: SNB removes EUR/CHF 1.20 floor (2015-01-15)
- **Expected Change**: CHF appreciation (~20%)
- **Actual Change**: -11.1% mean shift
- **Data Points**: 181
- **Source**: https://www.snb.ch/en/publications/communication/press-releases/2015/pre_20150115

### DEXUSUK: U.S. Dollars to U.K. Pound Sterling Spot Exchange Rate
- **Event**: Brexit referendum result day (2016-06-24)
- **Expected Change**: GBP decline (~8-10%)
- **Actual Change**: -9.7% mean shift
- **Data Points**: 181
- **Source**: https://www.electoralcommission.org.uk/research-reports-and-data/our-reports-and-data-past-elections-and-referendums/report-23-june-2016-referendum-uks-membership-european-union

### TSLA: Tesla Inc. Stock Price
- **Event**: Tesla S&P 500 inclusion announced (2020-11-16)
- **Expected Change**: Stock surge (~40%+ over weeks)
- **Actual Change**: 36.8% mean shift
- **Data Points**: 87
- **Source**: https://www.spglobal.com/spdji/en/documents/indexnews/announcements/20201116-2005955/2005955_spdji_announcements_111620.pdf

### DGS2: Market Yield on U.S. Treasury Securities, 2-Year
- **Event**: SVB collapse / front-end yield crash (2023-03-13)
- **Expected Change**: Yield decline (~100bp)
- **Actual Change**: -22.7% mean shift
- **Data Points**: 121
- **Source**: https://www.fdic.gov/news/press-releases/2023/pr23016.html

### VIXCLS: CBOE Volatility Index: VIX
- **Event**: COVID volatility peak (2020-03-16)
- **Expected Change**: VIX spike (15 to 80+)
- **Actual Change**: 214.0% mean shift
- **Data Points**: 241
- **Source**: https://www.cboe.com/tradable_products/vix/

### BA: Boeing Co. Stock Price
- **Event**: FAA orders 737 MAX grounding (2019-03-13)
- **Expected Change**: Stock decline (~15%)
- **Actual Change**: -17.8% mean shift
- **Data Points**: 129
- **Source**: https://www.transportation.gov/briefing-room/statement-temporary-grounding-boeing-737-max-aircraft-operated-us-airlines-or-us

