
import pandas as pd

df = pd.read_csv("data/college_faq.csv")

df = df.dropna()
df = df.drop_duplicates()

print("Dataset Loaded Successfully!")
print(df)

print("\nTotal Records:", len(df))

