import sqlite3
from pathlib import Path
from src.severity import estimate_severity

connection = sqlite3.connect("database/agrivision.db")

rows = connection.execute("""
    SELECT id, image_name
    FROM predictions
    WHERE severity = 'Unknown'
""").fetchall()

updated = 0

for prediction_id, image_name in rows:
    image_path = Path("static/uploads") / image_name

    if image_path.exists():
        result = estimate_severity(image_path)

        connection.execute("""
            UPDATE predictions
            SET affected_area = ?, severity = ?
            WHERE id = ?
        """, (
            result["affected_area"],
            result["severity"],
            prediction_id
        ))

        print(prediction_id, result)
        updated += 1

connection.commit()
connection.close()

print(f"Successfully updated {updated} old records.")
