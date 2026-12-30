"""Day 9 coding drill: SQL patterns on a small e-commerce database (SQLite, standard library only).

Run with: python day09_sql_drill.py
Builds a seeded synthetic database in memory, then runs five interview-style queries
and two classic traps. Every number printed is reported in the Day 9 chapter.
"""
import sqlite3
import random
from datetime import date, timedelta

random.seed(9)
con = sqlite3.connect(":memory:")
cur = con.cursor()
print("SQLite version:", sqlite3.sqlite_version)

# ---------------------------------------------------------------- schema
cur.executescript("""
CREATE TABLE customers (customer_id INTEGER PRIMARY KEY, signup_date TEXT, prime INTEGER);
CREATE TABLE products  (product_id INTEGER PRIMARY KEY, category TEXT, price REAL);
CREATE TABLE orders    (order_id INTEGER PRIMARY KEY, customer_id INTEGER, order_date TEXT);
CREATE TABLE order_items (order_id INTEGER, product_id INTEGER, qty INTEGER);
CREATE TABLE addresses (customer_id INTEGER, city TEXT);   -- several rows per customer
""")

start = date(2026, 1, 1)
n_cust = 500
for c in range(1, n_cust + 1):
    signup = start + timedelta(days=random.randint(0, 89))          # Jan-Mar 2026 cohorts
    cur.execute("INSERT INTO customers VALUES (?,?,?)", (c, signup.isoformat(), int(random.random() < 0.4)))
    for _ in range(random.choice([1, 1, 2, 3])):                     # 1-3 addresses each
        cur.execute("INSERT INTO addresses VALUES (?,?)", (c, random.choice(["Seattle", "Boston", "Austin"])))

cats = ["Books", "Electronics", "Home", "Grocery"]
for p in range(1, 41):
    cur.execute("INSERT INTO products VALUES (?,?,?)", (p, cats[(p - 1) % 4], round(random.uniform(5, 120), 2)))

oid = 0
for c, signup, prime in cur.execute("SELECT * FROM customers").fetchall():
    s = date.fromisoformat(signup)
    n_orders = 0 if random.random() < 0.2 else random.randint(1, 8 if prime else 4)   # 20% never buy
    for _ in range(n_orders):
        oid += 1
        d = s + timedelta(days=random.randint(0, 150))
        if d > date(2026, 6, 30):
            continue
        cur.execute("INSERT INTO orders VALUES (?,?,?)", (oid, c, d.isoformat()))
        for _ in range(random.randint(1, 3)):
            cur.execute("INSERT INTO order_items VALUES (?,?,?)", (oid, random.randint(1, 40), random.randint(1, 2)))
con.commit()

def show(title, sql, limit=None):
    rows = cur.execute(sql).fetchall()
    cols = [d[0] for d in cur.description]
    print(f"\n-- {title} ({len(rows)} rows)")
    print(" | ".join(cols))
    for r in rows[:limit] if limit else rows:
        print(" | ".join(f"{v:.3f}" if isinstance(v, float) else str(v) for v in r))
    return rows

# ---------------------------------------------------------------- Q1 left join with zeros
q1 = show("Q1 orders per customer, including non-buyers: distribution", """
WITH per_cust AS (
  SELECT c.customer_id, COUNT(o.order_id) AS n_orders          -- not COUNT(*)
  FROM customers c LEFT JOIN orders o ON o.customer_id = c.customer_id
  GROUP BY c.customer_id)
SELECT n_orders, COUNT(*) AS customers FROM per_cust GROUP BY n_orders ORDER BY n_orders
""")

# ---------------------------------------------------------------- Q2 days between first and second order
show("Q2 days between 1st and 2nd order, by Prime status", """
WITH ranked AS (
  SELECT o.customer_id, o.order_date,
         ROW_NUMBER() OVER (PARTITION BY o.customer_id ORDER BY o.order_date, o.order_id) AS rn
  FROM orders o),
gaps AS (
  SELECT f.customer_id, julianday(s.order_date) - julianday(f.order_date) AS gap
  FROM ranked f JOIN ranked s ON s.customer_id = f.customer_id AND f.rn = 1 AND s.rn = 2)
SELECT c.prime, COUNT(*) AS customers, ROUND(AVG(g.gap), 1) AS mean_gap_days
FROM gaps g JOIN customers c USING (customer_id)
GROUP BY c.prime ORDER BY c.prime
""")

# ---------------------------------------------------------------- Q3 top-3 products per category
show("Q3 top 3 products by revenue within each category", """
WITH rev AS (
  SELECT p.category, p.product_id, SUM(oi.qty * p.price) AS revenue
  FROM order_items oi JOIN products p USING (product_id)
  GROUP BY p.category, p.product_id),
ranked AS (
  SELECT *, RANK() OVER (PARTITION BY category ORDER BY revenue DESC) AS rk FROM rev)
SELECT category, product_id, ROUND(revenue, 2) AS revenue, rk
FROM ranked WHERE rk <= 3 ORDER BY category, rk
""")

# ---------------------------------------------------------------- Q4 7-day rolling revenue with a calendar
q4 = show("Q4 7-day rolling revenue (calendar-joined), last 5 days of June", """
WITH RECURSIVE cal(d) AS (
  SELECT '2026-01-01' UNION ALL SELECT date(d, '+1 day') FROM cal WHERE d < '2026-06-30'),
daily AS (
  SELECT o.order_date AS d, SUM(oi.qty * p.price) AS revenue
  FROM orders o JOIN order_items oi USING (order_id) JOIN products p USING (product_id)
  GROUP BY o.order_date),
filled AS (
  SELECT cal.d, COALESCE(daily.revenue, 0) AS revenue FROM cal LEFT JOIN daily ON daily.d = cal.d)
SELECT d, ROUND(revenue, 2) AS revenue,
       ROUND(SUM(revenue) OVER (ORDER BY d ROWS BETWEEN 6 PRECEDING AND CURRENT ROW), 2) AS rolling_7d
FROM filled ORDER BY d DESC LIMIT 5
""")

# ---------------------------------------------------------------- Q5 cohort retention
show("Q5 share of each signup-month cohort ordering in month k after signup", """
WITH cohort AS (
  SELECT customer_id, strftime('%Y-%m', signup_date) AS cohort,
         CAST(strftime('%Y', signup_date) AS INT) * 12 + CAST(strftime('%m', signup_date) AS INT) AS cm
  FROM customers),
act AS (
  SELECT DISTINCT o.customer_id,
         CAST(strftime('%Y', o.order_date) AS INT) * 12 + CAST(strftime('%m', o.order_date) AS INT) AS om
  FROM orders o),
sizes AS (SELECT cohort, COUNT(*) AS n FROM cohort GROUP BY cohort)
SELECT c.cohort, s.n AS cohort_size,
       ROUND(1.0 * SUM(a.om - c.cm = 0) / s.n, 3) AS m0,
       ROUND(1.0 * SUM(a.om - c.cm = 1) / s.n, 3) AS m1,
       ROUND(1.0 * SUM(a.om - c.cm = 2) / s.n, 3) AS m2,
       ROUND(1.0 * SUM(a.om - c.cm = 3) / s.n, 3) AS m3
FROM cohort c JOIN sizes s USING (cohort) LEFT JOIN act a ON a.customer_id = c.customer_id
GROUP BY c.cohort ORDER BY c.cohort
""")

# ---------------------------------------------------------------- traps
print("\n-- Trap A: COUNT(*) after a LEFT JOIN counts non-buyers as one order")
right = cur.execute("SELECT COUNT(o.order_id) * 1.0 / COUNT(DISTINCT c.customer_id) FROM customers c "
                    "LEFT JOIN orders o ON o.customer_id = c.customer_id").fetchone()[0]
wrong = cur.execute("SELECT COUNT(*) * 1.0 / COUNT(DISTINCT c.customer_id) FROM customers c "
                    "LEFT JOIN orders o ON o.customer_id = c.customer_id").fetchone()[0]
print(f"orders per customer: correct {right:.3f}, COUNT(*) {wrong:.3f}")

print("\n-- Trap B: joining to a one-to-many table before summing fans out revenue")
true_rev = cur.execute("SELECT SUM(oi.qty * p.price) FROM order_items oi JOIN products p USING (product_id)").fetchone()[0]
fan_rev = cur.execute("SELECT SUM(oi.qty * p.price) FROM order_items oi JOIN products p USING (product_id) "
                      "JOIN orders o USING (order_id) JOIN addresses a ON a.customer_id = o.customer_id").fetchone()[0]
print(f"total revenue: correct {true_rev:,.2f}, after joining addresses {fan_rev:,.2f} "
      f"(inflated {fan_rev / true_rev:.2f}x)")
