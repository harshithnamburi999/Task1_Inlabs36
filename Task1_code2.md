```python
import pandas as pd
from sklearn.datasets import load_iris

# Load Iris dataset from sklearn
iris_raw = load_iris()


iris_df = pd.DataFrame(data=iris_raw.data, columns=iris_raw.feature_names)

# Map numeric targets to taxonomic species names
iris_df['species_id'] = iris_raw.target
species_mapping = {i: name for i, name in enumerate(iris_raw.target_names)}
iris_df['species_name'] = iris_df['species_id'].map(species_mapping)

print("Iris dimensions:", iris_df.shape)
print("Missing entries checking:\n", iris_df.isnull().sum())
print(iris_df.head(3))


# Calculating central tendency across variables
for col in iris_raw.feature_names:
    mean_val = iris_df[col].mean()
    median_val = iris_df[col].median()
    mode_val = iris_df[col].mode()[0]
    print(f"Feature: {col}")
    print(f"  Mean:   {mean_val:.4f} cm")
    print(f"  Median: {median_val:.4f} cm")
    print(f"  Mode:   {mode_val:.4f} cm")
    print("-" * 40)


# Calculating dispersion characteristics
for col in iris_raw.feature_names:
    variance = iris_df[col].var()
    std_dev = iris_df[col].std()
    data_range = iris_df[col].max() - iris_df[col].min()
    q1 = iris_df[col].quantile(0.25)
    q3 = iris_df[col].quantile(0.75)
    print(f"Feature: {col}")
    print(f"  Variance:           {variance:.4f}")
    print(f"  Std Deviation:      {std_dev:.4f}")
    print(f"  Range (Max - Min):  {data_range:.4f}")
    print(f"  IQR (Q3 - Q1):      {q3 - q1:.4f}")
    print("-" * 40)

# Evaluating distribution moments
for col in iris_raw.feature_names:
    skewness = iris_df[col].skew()
    kurtosis = iris_df[col].kurt()
    print(f"Feature: {col}")
    print(f"  Skewness (Asymmetry): {skewness:.4f}")
    print(f"  Kurtosis (Tails):     {kurtosis:.4f}")
    print("-" * 40)


```

    Iris dimensions: (150, 6)
    Missing entries checking:
     sepal length (cm)    0
    sepal width (cm)     0
    petal length (cm)    0
    petal width (cm)     0
    species_id           0
    species_name         0
    dtype: int64
       sepal length (cm)  sepal width (cm)  petal length (cm)  petal width (cm)  \
    0                5.1               3.5                1.4               0.2   
    1                4.9               3.0                1.4               0.2   
    2                4.7               3.2                1.3               0.2   
    
       species_id species_name  
    0           0       setosa  
    1           0       setosa  
    2           0       setosa  
    Feature: sepal length (cm)
      Mean:   5.8433 cm
      Median: 5.8000 cm
      Mode:   5.0000 cm
    ----------------------------------------
    Feature: sepal width (cm)
      Mean:   3.0573 cm
      Median: 3.0000 cm
      Mode:   3.0000 cm
    ----------------------------------------
    Feature: petal length (cm)
      Mean:   3.7580 cm
      Median: 4.3500 cm
      Mode:   1.4000 cm
    ----------------------------------------
    Feature: petal width (cm)
      Mean:   1.1993 cm
      Median: 1.3000 cm
      Mode:   0.2000 cm
    ----------------------------------------
    Feature: sepal length (cm)
      Variance:           0.6857
      Std Deviation:      0.8281
      Range (Max - Min):  3.6000
      IQR (Q3 - Q1):      1.3000
    ----------------------------------------
    Feature: sepal width (cm)
      Variance:           0.1900
      Std Deviation:      0.4359
      Range (Max - Min):  2.4000
      IQR (Q3 - Q1):      0.5000
    ----------------------------------------
    Feature: petal length (cm)
      Variance:           3.1163
      Std Deviation:      1.7653
      Range (Max - Min):  5.9000
      IQR (Q3 - Q1):      3.5000
    ----------------------------------------
    Feature: petal width (cm)
      Variance:           0.5810
      Std Deviation:      0.7622
      Range (Max - Min):  2.4000
      IQR (Q3 - Q1):      1.5000
    ----------------------------------------
    Feature: sepal length (cm)
      Skewness (Asymmetry): 0.3149
      Kurtosis (Tails):     -0.5521
    ----------------------------------------
    Feature: sepal width (cm)
      Skewness (Asymmetry): 0.3190
      Kurtosis (Tails):     0.2282
    ----------------------------------------
    Feature: petal length (cm)
      Skewness (Asymmetry): -0.2749
      Kurtosis (Tails):     -1.4021
    ----------------------------------------
    Feature: petal width (cm)
      Skewness (Asymmetry): -0.1030
      Kurtosis (Tails):     -1.3406
    ----------------------------------------
    


```python
# Segmenting by class species using groupby
grouped_species = iris_df.groupby('species_name')

print("--- Group-Wise Mean Values ---")
print(grouped_species[iris_raw.feature_names].mean())

print("\n--- Group-Wise Standard Deviation Profiles ---")
print(grouped_species[iris_raw.feature_names].std())


aggregated_stats = iris_df.groupby('species_name')['petal length (cm)'].agg(['mean', 'median', 'std', 'skew'])
print("Aggregated Statistics (Petal Length):\n", aggregated_stats)

```

    --- Group-Wise Mean Values ---
                  sepal length (cm)  sepal width (cm)  petal length (cm)  \
    species_name                                                           
    setosa                    5.006             3.428              1.462   
    versicolor                5.936             2.770              4.260   
    virginica                 6.588             2.974              5.552   
    
                  petal width (cm)  
    species_name                    
    setosa                   0.246  
    versicolor               1.326  
    virginica                2.026  
    
    --- Group-Wise Standard Deviation Profiles ---
                  sepal length (cm)  sepal width (cm)  petal length (cm)  \
    species_name                                                           
    setosa                 0.352490          0.379064           0.173664   
    versicolor             0.516171          0.313798           0.469911   
    virginica              0.635880          0.322497           0.551895   
    
                  petal width (cm)  
    species_name                    
    setosa                0.105386  
    versicolor            0.197753  
    virginica             0.274650  
    Aggregated Statistics (Petal Length):
                    mean  median       std      skew
    species_name                                   
    setosa        1.462    1.50  0.173664  0.106394
    versicolor    4.260    4.35  0.469911 -0.606508
    virginica     5.552    5.55  0.551895  0.549445
    


```python

```
