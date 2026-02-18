import pandas as pd
import numpy as np

# Load dataset
df = pd.read_csv('data.csv')

# Drop same cols as training
df.drop(['id', 'Unnamed: 32'], axis=1, inplace=True)

# Map diagnosis for calculation (though we only need feature means)
# df['diagnosis'] = df['diagnosis'].map({'M': 1, 'B': 0})

# Features (drop target)
X = df.drop('diagnosis', axis=1)

# Write to file
with open('breast_cancer_means.txt', 'w') as f:
    f.write(str(X.mean().to_dict()))
