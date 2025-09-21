
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

try:
    df = sns.load_dataset('iris')
    
except FileNotFoundError:
    print("Error: Dataset file not found. Check the file path.")
except Exception as e:
    print("Error loading dataset:", e)

# Display first few rows
print("First 5 rows of the dataset:")
print(df.head())

# Check structure: data types, missing values
print("\nInfo about the dataset:")
print(df.info())

print("\nMissing values per column:")
print(df.isnull().sum())

# Clean dataset (drop or fill missing values)
df = df.dropna()   # or df.fillna(value) to fill missing values

# ---------------------------
# Task 2: Basic Data Analysis
# ---------------------------

# Basic statistics of numerical columns
print("\nStatistical Summary:")
print(df.describe())

# Group by a categorical column and compute mean of numerical column
grouped = df.groupby('species')['sepal_length'].mean()
print("\nAverage Sepal Length per Species:")
print(grouped)

# Example finding: which species has longest sepal_length on average
longest_species = grouped.idxmax()
print(f"\nSpecies with the longest average sepal length: {longest_species}")

# ---------------------------
# Task 3: Data Visualization
# ---------------------------

# 1. Line chart showing trends over index (e.g., sepal_length trend)
plt.figure(figsize=(8,5))
plt.plot(df.index, df['sepal_length'], color='blue', label='Sepal Length')
plt.title('Sepal Length Trend over Index')
plt.xlabel('Index')
plt.ylabel('Sepal Length')
plt.legend()
plt.show()

# 2. Bar chart: average petal length per species
plt.figure(figsize=(8,5))
sns.barplot(x='species', y='petal_length', data=df, estimator='mean', palette='muted')
plt.title('Average Petal Length per Species')
plt.xlabel('Species')
plt.ylabel('Average Petal Length')
plt.show()

# 3. Histogram of a numerical column (e.g., sepal_width)
plt.figure(figsize=(8,5))
plt.hist(df['sepal_width'], bins=10, color='green', edgecolor='black')
plt.title('Distribution of Sepal Width')
plt.xlabel('Sepal Width')
plt.ylabel('Frequency')
plt.show()

# 4. Scatter plot: sepal length vs petal length
plt.figure(figsize=(8,5))
sns.scatterplot(x='sepal_length', y='petal_length', hue='species', data=df, palette='deep')
plt.title('Sepal Length vs Petal Length')
plt.xlabel('Sepal Length')
plt.ylabel('Petal Length')
plt.legend(title='Species')
plt.show()
