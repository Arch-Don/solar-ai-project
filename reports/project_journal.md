## Decisions
1. "Solar_Energy_Generation.csv" and "Weather_Data_reordered_all.csv" was merged on *CampusKey* ,*Timestamp*  
2. *Left Merger* was used because "Solar_Energy_Generation.csv" had more rows and it was our main dataset. It helps us keeps every generation record while adding weather information where available 
3. I checked for :
    - Missing Values
    - Duplicate rows
    - start and end date of the dataset
4. Missing values and approaches
| Type of Missing Value                | Action                                                 |
| ------------------------------------ | ------------------------------------------------------ |
| Expected nighttime `SolarGeneration` | Likely replace with `0` after verification             |
| Weather values                       | Impute using a suitable method (we'll compare options) |
| Random missing sensor values         | Investigate individually                               |
| Site-specific anomalies              | Analyze separately before deciding                     |

## Data Cleaning Decisions

### Duplicates
- Removed only exact duplicate rows.

### Time Features
- Extracted Hour, Day, Month, Year, and DayOfWeek from the timestamp.

### SolarGeneration
- Preserved missing values.
- Added a SolarGenerationMissing flag.
- Will decide later whether nighttime NaNs should become zero.

### Weather Data
- Interpolated missing values within each CampusKey using linear interpolation.
## Missing Value Strategy

### Weather Variables
- Linear interpolation within each CampusKey for:
  - AirTemperature
  - ApparentTemperature
  - DewPointTemperature
  - RelativeHumidity
  - WindSpeed

Reason:
Weather changes gradually over time, making interpolation appropriate.

### WindDirection
- Not interpolated initially.

Reason:
Wind direction is circular (0° ≈ 360°), so linear interpolation may produce invalid values.

### SolarGeneration
- No imputation performed yet.

Reason:
Missing values appear to follow a strong day/night pattern. Further investigation is required before deciding whether nighttime `NaN`s should be replaced with `0`.

## SolarGeneration Missing Values

### Findings
- 99.97% of nighttime observations were missing.
- 29.96% of daytime observations were missing.

### Interpretation
Nighttime missing values are consistent with periods of no solar production.

Daytime missing values likely represent genuine missing observations and require separate treatment.

### Decision
- Replace only nighttime missing values with 0.
- Preserve daytime missing values until further investigation.

***WindDirection was excluded from the final model because of extensive missing data, particularly at Campus 5 (96.37% missing). Imputing such a large proportion of values was considered likely to introduce bias, so the feature was removed.***