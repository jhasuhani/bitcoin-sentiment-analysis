# Bitcoin Market Sentiment vs Hyperliquid Trader Performance Analysis

## Assignment Objective

The objective of this project is to analyze the relationship between Bitcoin market sentiment and trader performance using Hyperliquid historical trading data.

The analysis aims to:

* Explore the impact of Fear & Greed sentiment on trading outcomes.
* Identify patterns in trader profitability.
* Compare performance across different market sentiment conditions.
* Generate insights that can support smarter trading decisions.

## Datasets Used

### 1. Bitcoin Market Sentiment Dataset

Columns:

* Date
* Fear & Greed Classification
* Sentiment Value

### 2. Hyperliquid Historical Trader Dataset

Columns:

* Account
* Symbol
* Execution Price
* Side
* Timestamp
* Closed PnL
* Trade-related metrics

## Methodology

1. Loaded and cleaned both datasets.
2. Converted timestamps into a common date format.
3. Merged trader data with Fear & Greed sentiment data using date.
4. Analyzed:

   * Average PnL by sentiment
   * Win rate by sentiment
   * Trade distribution
   * Coin-wise performance
   * Long vs Short performance
   * Monthly PnL trends
5. Generated visualizations and insights.

## Key Findings

* Fear periods showed higher average profitability than Neutral periods.
* Market sentiment had a measurable influence on trading performance.
* Different symbols exhibited different performance patterns across sentiment zones.
* Historical sentiment data can be used as an additional decision-support indicator.

## Generated Visualizations

* Dashboard Overview
* Fear & Greed Classification Analysis
* Monthly PnL Trend Analysis

All generated charts are available in the `output_charts` folder.

## Technologies Used

* Python
* Pandas
* NumPy
* Matplotlib
* Seaborn

## How to Run

```bash
python analysis.py
```

## Output

The project generates:

* Analytical charts
* Trading performance insights
* Summary report
