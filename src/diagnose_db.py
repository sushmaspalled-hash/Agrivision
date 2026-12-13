import sqlite3
from pathlib import Path

db = Path("database/agrivision.db").resolve()
print("Database:", db)

connection = sqlite3.connect(db)

tables = connection.execute(
    "SELECT name FROM sqlite_master WHERE type='table'"
).fetchall()
print("Tables:", tables)

count = connection.execute(
    "SELECT COUNT(*) FROM predictions"
).fetchone()[0]
print("Saved predictions:", count)

rows = connection.execute(
    "SELECT * FROM predictions ORDER BY id DESC LIMIT 5"
).fetchall()

for row in rows:
    print(row)

connection.close()
