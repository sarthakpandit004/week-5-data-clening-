import csv, random, os

random.seed(42)

regions    = ["North", "South", "East", "West", None]
categories = ["Electronics", "Clothing", "Food", "Sports", "Books", None]
names      = [
    "Alice","Bob","Charlie","Diana","Eve","Frank","Grace","Henry",
    "Ivy","Jack","Karen","Leo","Mia","Noah","Olivia","Paul",
    "Quinn","Rachel","Sam","Tina","Uma","Victor","Wendy","Xander",
    "Yara","Zane", None, "Alice","Bob","Charlie"
]

os.makedirs("data", exist_ok=True)

with open("data/sales.csv", "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["id","name","age","region","category","sales_amount","quantity"])
    for i in range(1, 201):
        w.writerow([
            i,
            random.choice(names),
            random.choice([random.randint(18, 65), None, -5, 150]),
            random.choice(regions),
            random.choice(categories),
            round(random.uniform(10.0, 5000.0), 2) if random.random() > 0.05 else None,
            random.randint(1, 100)
        ])

print("sales.csv created — 200 rows")

with open("data/products.csv", "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["product_id","product_name","category","price","stock"])
    cats = ["Electronics","Clothing","Food","Sports","Books"]
    pnames = [
        "Laptop","Phone","Tablet","Headphones","Camera",
        "T-Shirt","Jeans","Jacket","Shoes","Hat",
        "Rice","Bread","Milk","Eggs","Juice",
        "Football","Tennis Racket","Yoga Mat","Dumbbells","Cycle",
        "Python Book","Data Science Book","Novel","Comic","Textbook"
    ]
    for i, pname in enumerate(pnames, 1):
        cat = cats[(i-1)//5]
        w.writerow([
            i, pname, cat,
            round(random.uniform(5.0, 2000.0), 2),
            random.randint(0, 500)
        ])

print("products.csv created — 25 rows")
