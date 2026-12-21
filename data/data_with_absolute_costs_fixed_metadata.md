# Metadata Supporting File – data_with_absolute_costs_fixed.csv

## 1. General Information
- **Title of dataset**: University Costs, Living Expenses, and QS Graduate
  Employability Rankings Dataset
- **File name**: `data_with_absolute_costs_fixed.csv`
- **Number of records**: 549
  *(the QS Graduate Employability Rankings 2022 list 550 institutions, all of
  which were queried during fee collection — see SM A1; one QS-listed
  institution is absent from the analytical dataset. Its identity and the
  reason for exclusion are documented in the repository issue tracker.)*
- **Number of variables**: 52
- **Geographic coverage**: Global (universities from multiple countries and cities)
- **Temporal coverage**: QS Graduate Employability Rankings: 2022 edition
  (`rank2022` and component scores); `rank2020` from the 2020 edition.
  Tuition fees: collected with Claude (Anthropic) in October 2025 via the
  AI-assisted protocol described in SM A1; the recorded fee schedules do not
  all refer to the same academic year (see SM A1). Converted at
  period-average 2024–2025 exchange rates (`usd_rate`). Cost-of-living and housing:
  Numbeo estimates (2025 collection) deflated to a **2023 monetary
  reference year** using country-specific headline CPI for 2023–2024
  (World Bank WDI); see `absolute_col_usd_2023_*`. Public funding shares:
  ETER reference year 2022, with a ±2-year imputation window (2020–2024).
  Note: fee variables are therefore expressed in 2024–2025 USD and
  cost-of-living variables in 2023 USD; the dataset has no single common
  monetary reference year.
- **File format**: CSV (comma-separated values)
- **Purpose**: Harmonized data on higher-education institutions, tuition fees
  (national and international), cost of living, housing, and QS Graduate
  Employability Rankings scores, for comparative and sensitivity analysis.

## 2. Variable List and Descriptions

| Column | Description | Type | Source |
|--------|-------------|------|--------|
| `institution` | Name of the higher education institution. | String | Institutional websites, QS. |
| `country` | Country where the institution is located. | String | Institutional websites. |
| `city` | City where the institution is located. | String | Institutional websites. |
| `rank2022` | Institution's rank in the QS Graduate Employability Rankings 2022. | String (exact rank or range, e.g. 301–500) | QS. |
| `rank2020` | Institution's rank in the QS Graduate Employability Rankings 2020. | String (exact rank or range) | QS. |
| `erscore`, `errank` | Employer Reputation score and rank. | String | QS Graduate Employability Rankings methodology. |
| `aoscore`, `aorank` | Alumni Outcomes score and rank. | String | QS Graduate Employability Rankings methodology. |
| `pescore`, `perank` | Partnerships with Employers (per faculty) score and rank. | String | QS Graduate Employability Rankings methodology. |
| `ecscore`, `ecrank` | Employer–Student Connections score and rank. | String | QS Graduate Employability Rankings methodology. |
| `gescore`, `gerank` | Graduate Employment Rate score and rank. | String | QS Graduate Employability Rankings methodology. |
| `score6` | QS overall employability score, where published. | String | QS. |
| `bachelornational_{min,max,avg}_usd` | Annual bachelor tuition, domestic students, USD. | Float | University fee schedules (converted). |
| `masternational_{min,max,avg}_usd` | Annual master tuition, domestic students, USD. | Float | University fee schedules (converted). |
| `bachelorinternational_{min,max,avg}_usd` | Annual bachelor tuition, international students, USD. | Float | University fee schedules (converted). |
| `masterinternational_{min,max,avg}_usd` | Annual master tuition, international students, USD. | Float | University fee schedules (converted). |
| `source` | Primary source of the tuition/cost record (incl. "institutional estimates" flag). | String | See Supporting Material A1. |
| `costoflivingindex`, `rentindex`, `costoflivingplusrentindex`, `groceriesindex`, `restaurantpriceindex`, `localpurchasingpowerindex` | Numbeo city-level indices (New York = 100). | Float/String | Numbeo (www.numbeo.com). |
| `housing_studio_city_{min,max,avg}_usd` | Annual studio rent, city centre, USD. | Integer | Numbeo. |
| `housing_1br_suburb_{min,max,avg}_usd` | Annual 1-bedroom rent, outside centre, USD. | Integer | Numbeo. |
| `housing_2br_city_{min,max,avg}_usd` | Annual 2-bedroom rent, city centre, USD. | Integer | Numbeo. |
| `housing_2br_suburb_{min,max,avg}_usd` | Annual 2-bedroom rent, outside centre, USD. | Integer | Numbeo. |
| `usd_rate` | Exchange rate (USD per unit of local currency) used to convert fee data. Period-average market rates for the 2024–2025 academic year, rounded to ~2 significant figures; verified against the recorded JPY, KRW, GBP and ARS values. See SM A1. | Float | BIS / OECD Main Economic Indicators (per SM A1). |
| `currency` | Local currency of the original data before conversion. | String | Institutional websites, Numbeo. |
| `absolute_col_usd_2023_min`, `absolute_col_usd_2023_max` | Estimated monthly cost-of-living range, USD, 2023 reference year. | Float | Numbeo, deflated/converted. |
| `pub_funding1` | Share of basic governmental allocation in total current revenues (European HEIs only). | Float | ETER (https://eter-project.com). |

## 3. Notes

- Missing values (`NaN`) indicate unavailable or non-reported data. QS
  component missingness broadly follows rank thresholds (er/ao missing for
  255/252 institutions, largely below rank 300; pe/ec/ge for 349/351/351,
  largely below rank 200) but is not confined to these bands: sporadic
  gaps occur throughout the ranking. In total 504 of 549 institutions lack
  at least one component score and 45 report all five (counts verified by
  `audit_data_quality.py`); see Supporting Material A1.
- Some rank variables are ranges (e.g., *301–500*).
- The `currency` field contains one composite value, `CZK/EUR`, for two
  Czech institutions whose fees are quoted in EUR; their `usd_rate` is the
  EUR rate.
- Diacritics in `institution` and `city` were restored with
  `tools/repair_mojibake.py` after a mixed-encoding conversion accident;
  see the script docstring for the provenance.
- All cost variables are standardized to USD using the reported `usd_rate`.
- Sources: **QS Graduate Employability Rankings 2022**, **Numbeo**, **ETER**,
  and institutional fee schedules collected via an AI-assisted protocol
  (Claude); see Supporting Material A1 for the collection and validation
  procedure.
  