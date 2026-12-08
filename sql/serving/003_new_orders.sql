-- Raw orders approved in [%(start)s, %(end)s): only what is known at approval time.
-- No delivery dates, status changes or reviews (no leakage). Used by the batch job and
-- the API smoke / load tests.
WITH items AS (
    SELECT oi.order_id,
           COUNT(*)                      AS n_items,
           COUNT(DISTINCT oi.product_id) AS n_products,
           COUNT(DISTINCT oi.seller_id)  AS n_sellers,
           SUM(oi.price)::FLOAT8         AS price,
           SUM(oi.freight_value)::FLOAT8 AS freight,
           SUM(p.product_weight_g)::FLOAT8 AS weight_g,
           SUM(p.product_length_cm * p.product_height_cm * p.product_width_cm)::FLOAT8
                                         AS volume_cm3
    FROM order_items oi
    JOIN products p ON p.product_id = oi.product_id
    GROUP BY oi.order_id
),
main_item AS (
    SELECT DISTINCT ON (order_id) order_id, seller_id, product_id
    FROM order_items
    ORDER BY order_id, price DESC, order_item_id
)
SELECT
    o.order_id,
    o.order_purchase_timestamp                          AS purchase_ts,
    o.order_approved_at                                 AS approved_ts,
    o.order_estimated_delivery_date::DATE               AS estimated_delivery_date,
    mi.seller_id,
    s.seller_state,
    c.customer_state,
    s.seller_zip_code_prefix                            AS seller_zip_prefix,
    c.customer_zip_code_prefix                          AS customer_zip_prefix,
    COALESCE(t.product_category_name_english, p.product_category_name, 'unknown')
                                                        AS category,
    i.price, i.freight, i.n_items, i.n_products, i.n_sellers, i.weight_g, i.volume_cm3
FROM orders o
JOIN customers c  ON c.customer_id = o.customer_id
JOIN items i      ON i.order_id = o.order_id
JOIN main_item mi ON mi.order_id = o.order_id
JOIN sellers s    ON s.seller_id = mi.seller_id
JOIN products p   ON p.product_id = mi.product_id
LEFT JOIN category_translation t ON t.product_category_name = p.product_category_name
WHERE o.order_approved_at >= %(start)s
  AND o.order_approved_at <  %(end)s
ORDER BY o.order_approved_at, o.order_id;
