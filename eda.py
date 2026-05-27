import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

df = pd.read_csv('data/diabetes.csv')

print(df.head())

print('\nInfo\n')
print(df.info())

print('\nNull Values\n')
print(df.isnull().sum())

print('\nStatistics\n')
print(df.describe())

print('\nOutcome Counts\n')
print(df['Outcome'].value_counts())

sns.countplot(x='Outcome', data=df)
plt.show()

plt.figure(figsize=(12, 8))

sns.heatmap(
    df.corr(),
    annot=True,
    cmap='coolwarm'
)

plt.show()