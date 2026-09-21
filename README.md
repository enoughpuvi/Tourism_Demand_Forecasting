# Tourism Demand Forecasting Dashboard

An interactive analytical dashboard for exploring and forecasting foreign tourist arrivals in India using quarterly data from 2005 to 2016.

---

## Overview

This project presents a complete, data-driven analysis of tourism demand through a professional Streamlit dashboard. It covers trend analysis, seasonal patterns, economic factor relationships, demand forecasting, and forecast evaluation — all derived directly from the provided dataset with no fabricated values.

The dashboard is designed to be accessible to non-technical audiences, using plain language throughout.

---

## Dataset link:
https://drive.google.com/file/d/1-ouxah9R-EByFgwIAT6sUZRpRz8Zftlv/view?usp=drive_link


---

## Features

- **5-tab analytical dashboard** covering the full analysis workflow
- **Interactive charts** — line charts, bar charts, heatmaps, scatter plots, box plots, and histograms
- **KPI cards** with key demand statistics
- **Seasonal pattern analysis** with Year × Quarter heatmap
- **Economic factor exploration** with dropdown selector and relationship strength visualisation
- **Demand forecasting** using Seasonal Naive and Exponential Smoothing approaches
- **Forecast accuracy review** with actual vs estimated comparison
- **Auto-generated plain-language insights** beneath every major chart
- **Dynamic key findings** computed from the actual data

---

## Technologies

| Library | Purpose |
|---------|---------|
| `streamlit` | Dashboard framework |
| `pandas` | Data loading and manipulation |
| `numpy` | Numerical calculations |
| `plotly` | Interactive charts and visualisations |

---

## Project Structure

```
tourism_demand_forecasting/
│
├── PurvaChavare_TourismDemandForecasting.py      # Main Streamlit application
├── requirements.txt                               # Python dependencies
├── README.md                                      # This file
├── PurvaChavare_TourismDemandForecasting_Report.docx  # Academic project report
│
└── data/
    ├── Tourism_Demand_Forecasting_Properly_Labelled.csv   # Primary dataset
    └── Tourism_Demand_Forecasting_Data_Dictionary.csv     # Variable descriptions
```

---

## Dataset

**File:** `data/Tourism_Demand_Forecasting_Properly_Labelled.csv`

- **Periods:** 48 quarterly observations (2005 Q1 – 2016 Q4)
- **Target variable:** `Foreign_Tourist_Arrivals` — Foreign tourist arrivals in India per quarter
- **Economic indicators:** GDP measures at current and constant prices across multiple sectors (seasonally adjusted and unadjusted), Foreign Exchange Earnings from tourism
- **Time fields:** `Year`, `Quarter`, `Period`, `Date`

Variable definitions are provided in `data/Tourism_Demand_Forecasting_Data_Dictionary.csv`.

---

## Installation

1. **Clone or download** this repository.

2. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

3. **Ensure the dataset is in place:**
   ```
   data/Tourism_Demand_Forecasting_Properly_Labelled.csv
   ```

---

## Running the Application

```bash
python -m streamlit run PurvaChavare_TourismDemandForecasting.py

or

streamlit run PurvaChavare_TourismDemandForecasting.py
```

The dashboard will open automatically in your browser at `http://localhost:8501`.

---

## Dashboard Tabs

| Tab | Content |
|-----|---------|
| 📊 Tourism Demand Overview | KPIs, arrivals over time, annual and quarterly summaries |
| 📈 Trends & Seasonal Patterns | Moving average trend, heatmap, seasonal box plots, distribution |
| 🔍 Factors Related to Demand | Correlation heatmap, scatter plots, factor-over-time charts |
| 🔮 Expected Tourist Demand | Forecasting with future projections and comparison chart |
| ✅ Forecast Review & Key Findings | Accuracy metrics, actual vs estimated charts, key findings |

---

## Notes

- All statistics and visualisations are computed dynamically from the dataset at runtime.
- No values have been hard-coded or fabricated.
- Forecasting approaches (Seasonal Naive, Exponential Smoothing) are evaluated on an out-of-sample test set (2015–2016).
- The dashboard is optimised for non-technical audiences with plain-language explanations throughout.
