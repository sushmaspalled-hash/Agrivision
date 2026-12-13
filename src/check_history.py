import sqlite3

connection = sqlite3.connect("database/agrivision.db")

rows = connection.execute(
    "SELECT * FROM predictions ORDER BY id DESC LIMIT 5"
).fetchall()

for row in rows:
    print(row)

connection.close()
