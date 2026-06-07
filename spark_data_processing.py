
from pyspark.sql import SparkSession
from pyspark.sql import functions as F
from pyspark.sql.types import (
    StructType, StructField, StringType, IntegerType,
    DoubleType, LongType
)
from pyspark.sql.window import Window

spark = (
    SparkSession.builder
    .appName("Week5_Spark_Assignment")
    .master("local[*]")
    .config("spark.sql.shuffle.partitions", "4")
    .config("spark.driver.memory", "2g")
    .getOrCreate()
)

spark.sparkContext.setLogLevel("ERROR")

print("=" * 60)
print("  Spark Version :", spark.version)
print("  App Name      :", spark.sparkContext.appName)
print("=" * 60)


print("\n[STEP 1]  Loading raw data …")

sales_schema = StructType([
    StructField("id",           IntegerType(), True),
    StructField("name",         StringType(),  True),
    StructField("age",          StringType(),  True),
    StructField("region",       StringType(),  True),
    StructField("category",     StringType(),  True),
    StructField("sales_amount", StringType(),  True),
    StructField("quantity",     IntegerType(), True),
])

sales_raw = (
    spark.read
    .option("header", "true")
    .option("nullValue", "None")
    .option("emptyValue", None)
    .schema(sales_schema)
    .csv("data/sales.csv")
)

products_df = (
    spark.read
    .option("header", "true")
    .option("inferSchema", "true")
    .csv("data/products.csv")
)

print("  sales_raw   rows :", sales_raw.count())
print("  products_df rows :", products_df.count())

print("\n  ── Raw Sales Schema ──")
sales_raw.printSchema()

print("  ── Sample Raw Rows (10) ──")
sales_raw.show(10, truncate=False)


print("\n[STEP 2]  Data Cleaning …")

sales_cast = (
    sales_raw
    .withColumn("age",          F.col("age").cast(IntegerType()))
    .withColumn("sales_amount", F.col("sales_amount").cast(DoubleType()))
)

print("  After casting — schema:")
sales_cast.printSchema()

sales_renamed = (
    sales_cast
    .withColumnRenamed("sales_amount", "revenue")
    .withColumnRenamed("id",           "sale_id")
)

before_dedup = sales_renamed.count()
sales_deduped = sales_renamed.dropDuplicates()
after_dedup   = sales_deduped.count()

print(f"\n  Duplicates removed : {before_dedup - after_dedup} rows")
print(f"  Rows after dedup   : {after_dedup}")

null_counts = sales_deduped.select([
    F.count(F.when(F.col(c).isNull(), c)).alias(c)
    for c in sales_deduped.columns
])
print("\n  Null counts per column:")
null_counts.show()

sales_nulls_handled = (
    sales_deduped
    .filter(F.col("name").isNotNull())
    .filter(F.col("revenue").isNotNull())
    .fillna({"region": "Unknown", "category": "Unknown"})
)

print(f"  Rows after null handling : {sales_nulls_handled.count()}")

sales_valid_age = (
    sales_nulls_handled
    .filter(
        F.col("age").isNull() |
        ((F.col("age") >= 18) & (F.col("age") <= 100))
    )
)

removed_bad_age = sales_nulls_handled.count() - sales_valid_age.count()
print(f"  Rows removed (invalid age) : {removed_bad_age}")

sales_clean = sales_valid_age.filter(F.col("revenue") > 0)
print(f"  Rows after full cleaning   : {sales_clean.count()}")

print("\n  ── Cleaned DataFrame (15 rows) ──")
sales_clean.show(15, truncate=False)


print("\n[STEP 3]  Filtering …")

df_age_filter = sales_clean.filter((F.col("age") >= 25) & (F.col("age") <= 45))
print(f"  Customers aged 25–45 : {df_age_filter.count()} rows")
df_age_filter.show(10, truncate=False)

df_electronics = sales_clean.filter(F.col("category") == "Electronics")
print(f"  Electronics sales  : {df_electronics.count()} rows")
df_electronics.show(10)

df_north_high = sales_clean.filter(
    (F.col("region") == "North") & (F.col("revenue") > 1000)
)
print(f"  North region, revenue > 1000 : {df_north_high.count()} rows")
df_north_high.show(10)

df_multi = sales_clean.filter(
    F.col("category").isin("Electronics", "Sports") &
    F.col("region").isin("East", "West")
)
print(f"  Electronics/Sports in East/West : {df_multi.count()} rows")
df_multi.show(10)


print("\n[STEP 4]  Aggregation Functions …")

print("  ── Overall Aggregations ──")
sales_clean.select(
    F.count("sale_id")       .alias("total_transactions"),
    F.countDistinct("name")  .alias("unique_customers"),
    F.sum("revenue")         .alias("total_revenue"),
    F.avg("revenue")         .alias("avg_revenue"),
    F.min("revenue")         .alias("min_revenue"),
    F.max("revenue")         .alias("max_revenue"),
    F.avg("age")             .alias("avg_age"),
    F.sum("quantity")        .alias("total_quantity_sold"),
).show(truncate=False)

print("  ── Revenue Distribution ──")
sales_clean.select(
    F.round(F.avg("revenue"),    2).alias("mean"),
    F.round(F.stddev("revenue"), 2).alias("stddev"),
    F.percentile_approx("revenue", 0.25).alias("Q1"),
    F.percentile_approx("revenue", 0.50).alias("median"),
    F.percentile_approx("revenue", 0.75).alias("Q3"),
).show()


print("\n[STEP 5]  GroupBy Aggregations …")

print("  ── Revenue by Category ──")
revenue_by_cat = (
    sales_clean
    .groupBy("category")
    .agg(
        F.count("sale_id")      .alias("num_transactions"),
        F.round(F.sum("revenue"),  2).alias("total_revenue"),
        F.round(F.avg("revenue"),  2).alias("avg_revenue"),
        F.round(F.min("revenue"),  2).alias("min_revenue"),
        F.round(F.max("revenue"),  2).alias("max_revenue"),
    )
    .orderBy(F.col("total_revenue").desc())
)
revenue_by_cat.show(truncate=False)

print("  ── Revenue by Region ──")
revenue_by_region = (
    sales_clean
    .groupBy("region")
    .agg(
        F.count("sale_id")              .alias("num_transactions"),
        F.round(F.sum("revenue"), 2)    .alias("total_revenue"),
        F.round(F.avg("revenue"), 2)    .alias("avg_revenue"),
    )
    .orderBy(F.col("total_revenue").desc())
)
revenue_by_region.show(truncate=False)

print("  ── Category × Region ──")
cross_tab = (
    sales_clean
    .groupBy("category", "region")
    .agg(
        F.count("sale_id")           .alias("transactions"),
        F.round(F.sum("revenue"), 2) .alias("total_revenue"),
    )
    .orderBy("category", F.col("total_revenue").desc())
)
cross_tab.show(40, truncate=False)

print("  ── Categories where total_revenue > 5000 (HAVING equivalent) ──")
high_rev_cats = revenue_by_cat.filter(F.col("total_revenue") > 5000)
high_rev_cats.show(truncate=False)

print("  ── Regions with > 20 transactions ──")
active_regions = revenue_by_region.filter(F.col("num_transactions") > 20)
active_regions.show(truncate=False)


print("\n[STEP 6]  Window Functions …")

window_cat = Window.partitionBy("category").orderBy(F.col("revenue").desc())

df_ranked = (
    sales_clean
    .withColumn("rank_in_category",    F.rank().over(window_cat))
    .withColumn("dense_rank_in_cat",   F.dense_rank().over(window_cat))
    .withColumn("cumulative_revenue",  F.round(F.sum("revenue").over(
        window_cat.rowsBetween(Window.unboundedPreceding, Window.currentRow)
    ), 2))
)

print("  ── Top 3 per Category (by revenue) ──")
(
    df_ranked
    .filter(F.col("rank_in_category") <= 3)
    .select("category","name","revenue","rank_in_category","cumulative_revenue")
    .orderBy("category","rank_in_category")
    .show(30, truncate=False)
)

window_overall = Window.orderBy("sale_id").rowsBetween(Window.unboundedPreceding, Window.currentRow)

df_running = (
    sales_clean
    .withColumn("running_qty", F.sum("quantity").over(window_overall))
    .select("sale_id","name","quantity","running_qty")
)
print("  ── Running Quantity Total (first 15 rows) ──")
df_running.show(15)


print("\n[STEP 7]  Joining with Products table …")

df_joined = (
    sales_clean
    .join(F.broadcast(products_df), on="category", how="left")
    .select(
        sales_clean["sale_id"],
        sales_clean["name"],
        sales_clean["category"],
        sales_clean["region"],
        sales_clean["revenue"],
        products_df["product_name"],
        products_df["price"].alias("unit_price"),
        products_df["stock"],
    )
)

print("  Joined rows:", df_joined.count())
df_joined.show(15, truncate=False)


print("\n[STEP 8]  Narrow vs Wide transformation demo …")

df_narrow = (
    sales_clean
    .withColumn("revenue_per_unit",
                F.round(F.col("revenue") / F.col("quantity"), 2))
    .filter(F.col("revenue_per_unit") > 50)
)
print(f"  Narrow transform result (rev/unit > 50) : {df_narrow.count()} rows")

df_wide = sales_clean.groupBy("category").count()
print("  Wide transform — row count per category:")
df_wide.orderBy("category").show()


print("\n[STEP 9]  Full Pipeline …")

final_report = (
    spark.read
        .option("header", "true")
        .option("nullValue", "None")
        .schema(sales_schema)
        .csv("data/sales.csv")

    .withColumn("age",          F.col("age").cast(IntegerType()))
    .withColumn("sales_amount", F.col("sales_amount").cast(DoubleType()))

    .withColumnRenamed("sales_amount", "revenue")
    .withColumnRenamed("id",           "sale_id")

    .dropDuplicates()

    .filter(F.col("name").isNotNull() & F.col("revenue").isNotNull())

    .fillna({"region": "Unknown", "category": "Unknown"})

    .filter(
        F.col("age").isNull() |
        ((F.col("age") >= 18) & (F.col("age") <= 100))
    )

    .filter(F.col("revenue") > 0)

    .filter((F.col("age") >= 25) & (F.col("age") <= 45))

    .groupBy("category", "region")
    .agg(
        F.count("sale_id")              .alias("transactions"),
        F.round(F.sum("revenue"),   2)  .alias("total_revenue"),
        F.round(F.avg("revenue"),   2)  .alias("avg_revenue"),
        F.round(F.max("revenue"),   2)  .alias("max_revenue"),
        F.sum("quantity")               .alias("total_units"),
    )

    .filter(F.col("transactions") >= 3)

    .orderBy(F.col("total_revenue").desc())
)

print("  ── Final Report: Category × Region (Age 25–45, ≥3 transactions) ──")
final_report.show(50, truncate=False)

final_report.coalesce(1).write.mode("overwrite").option("header", "true").csv("outputs/final_report")
print("  Output saved → outputs/final_report/")


print("\n[STEP 10]  Schema utilities …")

print("  ── Final clean DataFrame schema ──")
sales_clean.printSchema()

print("  ── describe() stats ──")
sales_clean.describe("age", "revenue", "quantity").show()

print("  ── Null check on clean data ──")
sales_clean.select([
    F.count(F.when(F.col(c).isNull(), c)).alias(c)
    for c in sales_clean.columns
]).show()


print("\n[STEP 11]  Caching demonstration …")

sales_clean.cache()

_ = sales_clean.count()

top5_revenue = sales_clean.orderBy(F.col("revenue").desc()).limit(5)
print("  ── Top 5 transactions by revenue (from cache) ──")
top5_revenue.show(truncate=False)

sales_clean.unpersist()
print("  Cache released.")


print("\n[STEP 12]  Spark SQL interface …")

sales_clean.createOrReplaceTempView("sales")

sql_result = spark.sql("""
    SELECT
        region,
        category,
        COUNT(*)                       AS transactions,
        ROUND(SUM(revenue), 2)         AS total_revenue,
        ROUND(AVG(revenue), 2)         AS avg_revenue,
        ROUND(MAX(revenue), 2)         AS max_sale
    FROM sales
    WHERE age BETWEEN 18 AND 60
    GROUP BY region, category
    HAVING COUNT(*) >= 2
    ORDER BY total_revenue DESC
    LIMIT 15
""")

print("  ── SQL Query Result (top 15) ──")
sql_result.show(truncate=False)

spark.stop()
print("  SparkSession stopped. Done.")
