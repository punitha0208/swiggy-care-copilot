## 1. Customer segments (K-Means)

Customer table: 1048 customers, columns ['orders_last_90d', 'avg_order_value_inr', 'customer_tenure_days'], standardised (all customers, a known simplification).

| K | inertia | silhouette |
| --- | --- | --- |
| 2 | 1473.6338 | 0.5337 |
| 3 | 465.9061 | 0.7 |
| 4 | 362.448 | 0.5825 |
| 5 | 305.2331 | 0.5777 |
| 6 | 260.3505 | 0.4919 |

Chosen K = **3**. The silhouette score is highest at K = 3 (0.7000); inertia always falls as K grows, so its 'elbow' is the second measure: going from K = 2 to K = 3 lowers inertia from 1473.6 to 465.9, while going from K = 3 to K = 4 lowers it only to 362.4. Both measures therefore point to the same K, and the segments are also easy to describe in business terms.

Segment profile (means per customer; refund rate is per order):

| segment | name | customers | orders_last_90d | avg_order_value_inr | customer_tenure_days | order_refund_rate_pct | orders |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 0 | Frequent loyalists | 412 | 14 | 278.58 | 704.57 | 9.9 | 2605 |
| 1 | Big-ticket regulars | 270 | 5.12 | 740 | 510.99 | 12.78 | 720 |
| 2 | New and occasional | 366 | 2.22 | 325.95 | 60.99 | 11.41 | 675 |

Segment names are chosen from the profile: the segment with the lowest tenure is 'New and occasional', the one with the most orders in 90 days is 'Frequent loyalists', and the one with the highest average order value is 'Big-ticket regulars'.
