import sqlite3
from pathlib import Path

Path("database").mkdir(exist_ok=True)

connection = sqlite3.connect("database/agrivision.db")

connection.execute("""
CREATE TABLE IF NOT EXISTS predictions (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    image_name TEXT NOT NULL,
    crop TEXT NOT NULL,
    disease TEXT NOT NULL,
    status TEXT NOT NULL,
    confidence REAL NOT NULL,
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
)
""")

connection.commit()
connection.close()

print("AgriVision database created successfully!")
print("Predictions table is ready.")
