import sqlite3

connection = sqlite3.connect("database/agrivision.db")

columns = [
    row[1] for row in connection.execute(
        "PRAGMA table_info(predictions)"
    ).fetchall()
]

if "affected_area" not in columns:
    connection.execute(
        "ALTER TABLE predictions ADD COLUMN affected_area REAL DEFAULT 0"
    )

if "severity" not in columns:
    connection.execute(
        "ALTER TABLE predictions ADD COLUMN severity TEXT DEFAULT 'Unknown'"
    )

connection.commit()

print("Database updated successfully!")
print("Current columns:")

for row in connection.execute("PRAGMA table_info(predictions)"):
    print(row[1])

connection.close()
