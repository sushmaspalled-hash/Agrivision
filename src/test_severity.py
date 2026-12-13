from severity import estimate_severity
from pathlib import Path

images = list(Path("static/uploads").glob("*"))

if images:
    result = estimate_severity(images[-1])
    print("Severity result:", result)
else:
    print("Upload a leaf image first.")
