-- =====================================================================
-- sql/olist/003_model_base.sql - raw facts per delivered order for the Day 4 model.
-- Read-only SELECT (no table is created). Python turns this into features.
--
-- Columns used ONLY to build the label and the point-in-time seller history
-- (never as model inputs): delivered_ts, is_late.
-- =====================================================================
WITH geo AS (                      -- one point per zip prefix, outliers outside Brazil removed
    SELECT geolocation_zip_code_prefix AS zip,
           AVG(geolocation_lat) AS lat,
           AVG(geolocation_lng) AS lng
    FROM geolocation
    WHERE geolocation_lat BETWEEN -34 AND 5.5
      AND geolocation_lng BETWEEN -74 AND -34
    GROUP BY geolocation_zip_code_prefix
),
items AS (
    SELECT oi.order_id,
           COUNT(*)                                   AS n_items,
           COUNT(DISTINCT oi.product_id)              AS n_products,
           COUNT(DISTINCT oi.seller_id)               AS n_sellers,
           SUM(oi.price)                              AS price,
           SUM(oi.freight_value)                      AS freight,
           SUM(p.product_weight_g)                    AS weight_g,
           SUM(p.product_length_cm * p.product_height_cm * p.product_width_cm)
                                                      AS volume_cm3
    FROM order_items oi
    JOIN products p ON p.product_id = oi.product_id
    GROUP BY oi.order_id
),
main_item AS (                     -- the most expensive item decides seller and category
    SELECT DISTINCT ON (order_id) order_id, seller_id, product_id
    FROM order_items
    ORDER BY order_id, price DESC, order_item_id
)
SELECT
    o.order_id,
    o.order_purchase_timestamp                                      AS purchase_ts,
    COALESCE(o.order_approved_at, o.order_purchase_timestamp)       AS prediction_ts,
    o.order_estimated_delivery_date                                 AS estimated_date,
    o.order_delivered_customer_date                                 AS delivered_ts,
    (o.order_delivered_customer_date::DATE
        > o.order_estimated_delivery_date::DATE)                    AS is_late,
    mi.seller_id,
    s.seller_state,
    c.customer_state,
    COALESCE(t.product_category_name_english, p.product_category_name, 'unknown')
                                                                    AS category,
    i.n_items, i.n_products, i.n_sellers,
    i.price::FLOAT8 AS price, i.freight::FLOAT8 AS freight,
    i.weight_g::FLOAT8 AS weight_g, i.volume_cm3::FLOAT8 AS volume_cm3,
    sg.lat AS seller_lat, sg.lng AS seller_lng,
    cg.lat AS customer_lat, cg.lng AS customer_lng
FROM orders o
JOIN customers c      ON c.customer_id = o.customer_id
JOIN items i          ON i.order_id = o.order_id
JOIN main_item mi     ON mi.order_id = o.order_id
JOIN sellers s        ON s.seller_id = mi.seller_id
JOIN products p       ON p.product_id = mi.product_id
LEFT JOIN category_translation t ON t.product_category_name = p.product_category_name
LEFT JOIN geo sg      ON sg.zip = s.seller_zip_code_prefix
LEFT JOIN geo cg      ON cg.zip = c.customer_zip_code_prefix
WHERE o.order_status = 'delivered'
  AND o.order_delivered_customer_date IS NOT NULL
ORDER BY prediction_ts, o.order_id;
