# EDA findings (Part A)

Computed by `python src/build_part_a.py` on the 4000 unique orders (the 80 exact duplicates removed, missing values skipped, no imputation yet, because exploration comes before cleaning).

## (a) Five-number summaries

| column | min | Q1 | median | Q3 | max |
| --- | --- | --- | --- | --- | --- |
| order_value_inr | 95 | 245 | 311 | 429 | 8874 |
| delivery_distance_km | 0.4 | 2.4 | 3.7 | 5.4 | 14 |
| actual_delivery_min | 13 | 39 | 49 | 59 | 290 |
| restaurant_rating | 2.5 | 3.7 | 4.1 | 4.4 | 5 |

Skewness: order_value_inr = 12.59, actual_delivery_min = 2.60, delivery_distance_km = 1.06, restaurant_rating = -0.14.

**Most skewed: `order_value_inr`** (skewness 12.59): a handful of extreme orders (up to 9,000 INR) and a long right tail of high-spend customers stretch the maximum far above the median.

## (b) Outliers by the 1.5 x IQR rule

| column | Q1 | Q3 | IQR | lower fence | upper fence | below lower | above upper | outliers |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| order_value_inr | 245 | 429 | 184 | -31 | 705 | 0 | 410 | 410 |
| delivery_distance_km | 2.4 | 5.4 | 3 | -2.1 | 9.9 | 0 | 105 | 105 |
| actual_delivery_min | 39 | 59 | 20 | 9 | 89 | 0 | 105 | 105 |
| restaurant_rating | 3.7 | 4.4 | 0.7 | 2.65 | 5.45 | 12 | 0 | 12 |

## (c) Correlation with refund_requested (Pearson, sorted by absolute value)

| column | correlation | abs |
| --- | --- | --- |
| delay_min | 0.3859 | 0.3859 |
| actual_delivery_min | 0.3323 | 0.3323 |
| restaurant_rating | -0.1226 | 0.1226 |
| order_hour | 0.0784 | 0.0784 |
| items_count | 0.0503 | 0.0503 |
| avg_order_value_inr | 0.0366 | 0.0366 |
| orders_last_90d | -0.0364 | 0.0364 |
| customer_tenure_days | -0.0175 | 0.0175 |
| delivery_distance_km | 0.0161 | 0.0161 |
| promised_eta_min | 0.0143 | 0.0143 |
| customer_age | -0.0074 | 0.0074 |
| order_value_inr | 0.0032 | 0.0032 |

`delay_min` (actual minus promised, derived on the fly) is included because it is the strongest signal. Correlations are small in general because only 10.67 percent of orders are refunds and the link with delay is not linear.

## (d) Refund rate by group (group-by aggregation)

**By city_tier**

| city_tier | orders | refunds | refund_rate_pct |
| --- | --- | --- | --- |
| Metro | 3183 | 320 | 10.05 |
| Tier-2 | 817 | 107 | 13.1 |

**By payment_mode**

| payment_mode | orders | refunds | refund_rate_pct |
| --- | --- | --- | --- |
| Card | 743 | 80 | 10.77 |
| Cash on Delivery | 694 | 84 | 12.1 |
| UPI | 2157 | 217 | 10.06 |
| Wallet | 406 | 46 | 11.33 |

**By weather**

| weather | orders | refunds | refund_rate_pct |
| --- | --- | --- | --- |
| Clear | 3230 | 314 | 9.72 |
| Rain | 770 | 113 | 14.68 |

Overall refund rate: 10.675 percent.
