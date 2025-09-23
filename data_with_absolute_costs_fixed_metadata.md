# Metadata Supporting File – data_with_absolute_costs_fixed.csv

## 1. General Information
- **Title of dataset**: University Costs, Living Expenses, and QS Employability Rankings Dataset  
- **File name**: `data_with_absolute_costs_fixed.csv`  
- **Number of records**: 549  
- **Number of variables**: 60  
- **Geographic coverage**: Global (universities from multiple countries and cities)  
- **Temporal coverage**: Data primarily from 2020–2023  
- **File format**: CSV (comma-separated values)  
- **Purpose**: To provide harmonized data on higher education institutions, tuition fees (national and international), cost of living, housing, and institutional rankings for comparative and sensitivity analysis.  

---

## 2. Variable List and Descriptions  

| Column | Description | Type | Source |
|--------|-------------|------|--------|
| `institution` | Name of the higher education institution. | String | Institutional websites, ranking databases. |
| `country` | Country where the institution is located. | String | Institutional websites. |
| `city` | City where the institution is located. | String | Institutional websites. |
| `rank2022` | Institution’s global ranking (2022). | String (categorical range or exact rank) | QS Higher Education rankings. |
| `rank2020` | Institution’s global ranking (2020). | String (categorical range or exact rank) | QS Higher Education rankings. |
| `erscore`, `errank` | Employer reputation score and rank. | String | QS Ranking database methodology. |
| `aoscore`, `aorank` | Academic reputation score and rank. | String | QS Ranking database methodology. |
| `pescore`, `perank` | Publications / research-related score and rank. | String | QS Ranking database methodology. |
| `ecscore`, `ecrank` | Citations / research excellence score and rank. | String | QS Ranking database methodology. |
| `gescore`, `gerank` | Graduate employability score and rank. | String | QS Ranking database methodology. |
| `score6` | Composite score (methodology-dependent). | String | QS Ranking database. |
| `bachelornational_min_usd`, `bachelornational_max_usd`, `bachelornational_avg_usd` | Annual tuition fees for bachelor programs (domestic students), in USD. | Float | University fee schedules (converted). |
| `masternational_min_usd`, `masternational_max_usd`, `masternational_avg_usd` | Annual tuition fees for master programs (domestic students), in USD. | Float | University fee schedules (converted). |
| `bachelorinternational_min_usd`, `bachelorinternational_max_usd`, `bachelorinternational_avg_usd` | Annual tuition fees for bachelor programs (international students), in USD. | Float | University fee schedules (converted). |
| `masterinternational_min_usd`, `masterinternational_max_usd`, `masterinternational_avg_usd` | Annual tuition fees for master programs (international students), in USD. | Float | University fee schedules (converted). |
| `costoflivingindex` | Numbeo cost of living index (city-level). | Float/String | Numbeo (www.numbeo.com). |
| `rentindex` | Numbeo rent index (city-level). | Float/String | Numbeo. |
| `costoflivingplusrentindex` | Numbeo combined cost of living + rent index. | Float/String | Numbeo. |
| `groceriesindex` | Numbeo groceries price index. | Float/String | Numbeo. |
| `restaurantpriceindex` | Numbeo restaurant price index. | Float/String | Numbeo. |
| `localpurchasingpowerindex` | Numbeo local purchasing power index. | Float/String | Numbeo. |
| `housing_studio_city_min_usd`, `housing_studio_city_max_usd`, `housing_studio_city_avg_usd` | Monthly cost of studio apartments in city centers, in USD. | Float | Numbeo. |
| `housing_1br_suburb_min_usd`, `housing_1br_suburb_max_usd`, `housing_1br_suburb_avg_usd` | Monthly cost of 1-bedroom apartments outside city center, in USD. | Float | Numbeo. |
| `housing_2br_city_min_usd`, `housing_2br_city_max_usd`, `housing_2br_city_avg_usd` | Monthly cost of 2-bedroom apartments in city centers, in USD. | Float | Numbeo. |
| `housing_2br_suburb_min_usd`, `housing_2br_suburb_max_usd`, `housing_2br_suburb_avg_usd` | Monthly cost of 2-bedroom apartments outside city center, in USD. | Float | Numbeo. |
| `usd_rate` | Exchange rate used to convert local currency to USD. | Float | XE.com / OANDA. |
| `source` | Primary source of tuition/cost data. | String | Institutional reports, Numbeo, exchange-rate sources. |
| `currency` | Local currency of original data before conversion. | String | Institutional websites, Numbeo. |
| `clean_errank`, `errank_num` | Cleaned numeric versions of employer rank. | Integer | Derived from `errank`. |
| `rank_midpoint2022`, `rank_midpoint2020` | Midpoint of ranking ranges. | Float | Derived field. |
| `ba_nat_fees_log` | Log-transformed national bachelor fees (USD). | Float | Derived field. |
| `rank_sq` | Squared rank value. | Integer | Derived field. |
| `fees_housing` | Combined estimate of tuition + housing costs. | Float | Derived. |
| `fees_housing_log` | Log-transformed tuition + housing costs. | Float | Derived. |
| `Unnamed: 57` | Empty placeholder column (no data). | Null | N/A. |
| `absolute_col_usd_2023_min`, `absolute_col_usd_2023_max` | Estimated minimum and maximum cost of living in USD (2023). | Float | Numbeo, adjusted to USD. |

---

## 3. Notes
- Missing values (`NaN`) indicate unavailable or non-reported data.  
- Some rank variables are given as ranges (e.g., *301–500*),.  
- All cost variables are standardized to USD using the reported `usd_rate`.  
- Sources include **QS World University Rankings**, **Numbeo**, and **Claude** for higher-education institutes fee schedules.  
