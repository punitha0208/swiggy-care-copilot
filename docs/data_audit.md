# Data audit (Part A)

All numbers below are produced by `python src/build_part_a.py` from the committed `data/raw/orders.csv`.

## 1. Raw orders: shape and types

Raw shape: **4080 rows x 21 columns**. Fully duplicated rows: **80**. After removing them: 4000 unique orders, 1048 distinct customers, 427 refunds (10.675 percent).

| column | dtype | missing (raw 4,080 rows) | missing (after dedup) |
| --- | --- | --- | --- |
| order_id | str | 0 | 0 |
| customer_id | str | 0 | 0 |
| order_date | str | 0 | 0 |
| order_hour | int64 | 0 | 0 |
| city | str | 0 | 0 |
| city_tier | str | 0 | 0 |
| cuisine_category | str | 0 | 0 |
| membership_level | str | 0 | 0 |
| payment_mode | str | 0 | 0 |
| weather | str | 0 | 0 |
| items_count | int64 | 0 | 0 |
| order_value_inr | int64 | 0 | 0 |
| delivery_distance_km | float64 | 0 | 0 |
| promised_eta_min | int64 | 0 | 0 |
| actual_delivery_min | int64 | 0 | 0 |
| restaurant_rating | float64 | 169 | 165 |
| customer_age | float64 | 195 | 189 |
| customer_tenure_days | int64 | 0 | 0 |
| orders_last_90d | int64 | 0 | 0 |
| avg_order_value_inr | int64 | 0 | 0 |
| refund_requested | int64 | 0 | 0 |

Only `restaurant_rating` and `customer_age` have missing values. `order_date` is stored as text (DD-MM-YYYY).

## 2. Numeric summary of the raw file (`df.describe()`, transposed)

| column | count | mean | std | min | 25% | 50% | 75% | max |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| order_hour | 4080 | 17.283 | 3.78 | 10 | 14 | 18 | 20 | 23 |
| items_count | 4080 | 3.589 | 1.584 | 1 | 2 | 3 | 5 | 9 |
| order_value_inr | 4080 | 397.344 | 370.4 | 95 | 244.75 | 312 | 430 | 8874 |
| delivery_distance_km | 4080 | 4.132 | 2.369 | 0.4 | 2.4 | 3.7 | 5.4 | 14 |
| promised_eta_min | 4080 | 36.512 | 9.917 | 15 | 29 | 35 | 42 | 80 |
| actual_delivery_min | 4080 | 50.958 | 18.84 | 13 | 39 | 49 | 59 | 290 |
| restaurant_rating | 3911 | 4.084 | 0.492 | 2.5 | 3.7 | 4.1 | 4.4 | 5 |
| customer_age | 3885 | 40.798 | 13.889 | 18 | 28 | 41 | 53 | 65 |
| customer_tenure_days | 4080 | 557.574 | 293.422 | 3 | 417.75 | 588 | 755 | 1309 |
| orders_last_90d | 4080 | 10.913 | 5.775 | 1 | 5 | 13 | 15 | 22 |
| avg_order_value_inr | 4080 | 370.72 | 184.174 | 156 | 262 | 298.5 | 355 | 963 |
| refund_requested | 4080 | 0.107 | 0.309 | 0 | 0 | 0 | 0 | 1 |

## 3. Cleaning choices (`clean_orders`)

- **Duplicates:** the 80 exact duplicate rows are removed, keeping the first occurrence, leaving 4000 rows with a unique `order_id`. They are copies of the same order, so keeping them would count one order twice and leak identical rows across a later train/test split.
- **Dates:** `order_date` is parsed with the explicit format `%d-%m-%Y`. Without it, pandas could read 03-04-2026 as March 4 instead of 3 April.
- **restaurant_rating (missing: 165):** filled with the **median** (4.1). Ratings are bounded to 2.5-5.0 and slightly left-skewed; the median stays a value a real rating can take and is not pulled by the low tail.
- **customer_age (missing: 189):** filled with the **median** (41.0). The median is robust, keeps the column's centre unchanged, and does not invent a fractional age the way a mean can.
- **Outliers in order_value_inr:** the 1.5 x IQR rule gives fences -31.0 to 705.0 INR and flags **410** orders in `is_high_value_order`. Only 8 orders are the injected extreme values (4,500-9,000 INR); the rest are ordinary orders in the right tail of a skewed spend distribution, mostly from the high-spend customer group. **Deleting them would be wrong here:** these are real orders that can raise refund requests, about 10 percent of the data would be lost, and a deployed model must score expensive orders too. They are flagged so models and reports can still treat them separately.
- **Data-quality note:** 1 Cash on Delivery order(s) exceed the 2,000 INR cap in policy P06 (ORD003542). The synthetic orders are not guaranteed to obey the handbook; the row is kept and only reported.
- **Known simplification:** the medians and IQR fences are computed on all rows, before any train/test split. Parts A and B compute cleaning and segmentation statistics on all rows by design.

Result of `clean_orders`: shape **(4000, 22)**, missing values **0**, unique `order_id`: **True**. Saved to `data/processed/orders_clean.csv`.

## 4. Feature engineering (`build_features`)

- **Date-time:** `order_month`, `order_dayofweek` (Monday = 0), `is_weekend` (Saturday/Sunday = 1).
- **Derived:** `delay_min = actual_delivery_min - promised_eta_min`, `delay_ratio = delay_min / promised_eta_min`, `value_per_item = order_value_inr / items_count`. A negative `delay_min` means the order arrived early and is kept as is.
- **distance_band:** manual bin edges (km) `[0, 2, 4, 6, 9, inf]`, labels `['0-2km', '2-4km', '4-6km', '6-9km', '9km+']`, first bin includes its left edge, last bin is open-ended. Observed distances run from 0.4 to 14.0 km, so every row lands in a band (missing bands: 0).

| distance_band | orders |
| --- | --- |
| 0-2km | 758 |
| 2-4km | 1471 |
| 4-6km | 1021 |
| 6-9km | 591 |
| 9km+ | 159 |

- **membership_level_code:** explicit mapping `{'Basic': 0, 'Silver': 1, 'Gold': 2}`. An alphabetical integer encoding would give Basic = 0, Gold = 1, Silver = 2, which puts Gold below Silver and tells a model that Silver is the highest level. The explicit mapping keeps Basic < Silver < Gold, matching the real order of orders per 90 days, so distances between codes mean something.
- **One-hot:** `city_tier`, `cuisine_category`, `payment_mode`, `weather` are one-hot encoded with fixed category lists, so a single new order produces the same columns as the full table. The original text columns are kept for grouping and fairness checks.
- **Retained for joins and target:** `customer_id`, `order_id`, `refund_requested`.
- **No scaling in this function.** Scaling needs the mean and standard deviation of a column. If they were computed here on all rows, information from the future test rows would shape the training features (data leakage) and the test score would be too optimistic. In Part B the scaler is fitted on the training part only and then applied to the test part.

Result of `build_features`: shape **(4000, 44)**. Saved to `data/processed/orders_features.csv`.

## 5. Environment

Python 3.14.3, NumPy 2.5.4, pandas 3.0.6. Counts above match the reference counts in the brief.
