import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

cm = pd.read_csv("reports/confusion_matrix.csv", index_col=0)

plt.figure(figsize=(16, 12))
sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Blues",
    xticklabels=True,
    yticklabels=True
)

plt.title("AgriVision - Confusion Matrix")
plt.xlabel("Predicted Disease")
plt.ylabel("Actual Disease")
plt.xticks(rotation=90)
plt.yticks(rotation=0)
plt.tight_layout()

plt.savefig("reports/confusion_matrix.png", dpi=300)
plt.show()

print("Heatmap saved in reports/confusion_matrix.png")
