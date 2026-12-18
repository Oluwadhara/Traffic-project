import pandas as pd
import matplotlib.pyplot as plt

df = pd.read_csv("traffic_detection_metrics.csv")

# Remove frames with no detections
df_nonzero = df[df["vehicle_count"] > 0]

print("\n=== CONFIDENCE METRICS SUMMARY ===")
print(f"Average confidence: {df_nonzero['avg_confidence'].mean():.3f}")
print(f"Minimum confidence: {df_nonzero['min_confidence'].min():.3f}")
print(f"Maximum confidence: {df_nonzero['max_confidence'].max():.3f}")
print(f"Average vehicles per frame: {df['vehicle_count'].mean():.2f}")

# Plot average confidence per frame
plt.figure()
plt.plot(df_nonzero["frame_id"], df_nonzero["avg_confidence"])
plt.xlabel("Frame ID")
plt.ylabel("Average Confidence")
plt.title("Average Detection Confidence per Frame")
plt.show()

# Histogram of confidence scores
plt.figure()
df_nonzero["avg_confidence"].hist(bins=20)
plt.xlabel("Confidence Score")
plt.ylabel("Frequency")
plt.title("Distribution of Detection Confidence Scores")
plt.show()