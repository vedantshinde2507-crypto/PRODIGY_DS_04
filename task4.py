import sys

import matplotlib.pyplot as plt
import pandas as pd

FILE_PATH = sys.argv[1] if len(sys.argv) > 1 else "twitter_training.csv"

# 1. Load data (file has no header row)
df = pd.read_csv(FILE_PATH, header=None,
                 names=["id", "entity", "sentiment", "text"])
print("Shape:", df.shape)
print("Missing values:\n", df.isnull().sum())

# 2. Clean data
df = df.dropna(subset=["text"])      # remove tweets with no text
df = df.drop_duplicates()            # remove duplicate rows
print("\nShape after cleaning:", df.shape)

# 3. Overall sentiment distribution
counts = df["sentiment"].value_counts()
print("\nSentiment counts:\n", counts)

# 4. Sentiment by brand/topic: net sentiment = % positive - % negative
pct = pd.crosstab(df["entity"], df["sentiment"], normalize="index") * 100
net = (pct["Positive"] - pct["Negative"]).sort_values()
print("\nMost positive brand :", net.index[-1], round(net.iloc[-1], 1))
print("Most negative brand :", net.index[0], round(net.iloc[0], 1))

# 5. Output: one image with both charts
fig, axes = plt.subplots(1, 2, figsize=(16, 8))

counts.plot(kind="bar", ax=axes[0], color="#1f77b4")
axes[0].set_title("Sentiment Analysis")
axes[0].set_xlabel("Sentiment")
axes[0].set_ylabel("Count")
axes[0].tick_params(axis="x", rotation=0)
for i, v in enumerate(counts.values):
    axes[0].text(i, v + 200, f"{v:,}", ha="center")

colors = ["#d62728" if v < 0 else "#2ca02c" for v in net.values]
axes[1].barh(net.index, net.values, color=colors)
axes[1].axvline(0, color="black", linewidth=0.8)
axes[1].set_title("Net Sentiment by Brand / Topic (% Positive - % Negative)")
axes[1].set_xlabel("Net sentiment (%)")
axes[1].tick_params(axis="y", labelsize=8)

plt.tight_layout()
plt.savefig("task4_output.png", dpi=150)
plt.show()
