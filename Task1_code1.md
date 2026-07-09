```python
import numpy as np

# ===========================
# Creating Arrays
# ===========================

arr1 = np.array([10, 20, 30, 40, 50])
print("1D Array:", arr1)

arr2 = np.array([[1, 2, 3],
                 [4, 5, 6]])
print("\n2D Array:\n", arr2)

# ===========================
# Special Arrays
# ===========================

print("\nZeros Array:")
print(np.zeros((2, 3)))

print("\nOnes Array:")
print(np.ones((3, 3)))

print("\nIdentity Matrix:")
print(np.eye(4))

print("\nArray with Range:")
print(np.arange(1, 11))

print("\nEven Numbers:")
print(np.arange(2, 21, 2))

print("\nLinearly Spaced Values:")
print(np.linspace(0, 10, 5))

# ===========================
# Array Properties
# ===========================

print("\nShape:", arr2.shape)
print("Size:", arr2.size)
print("Dimensions:", arr2.ndim)
print("Data Type:", arr2.dtype)

# ===========================
# Mathematical Operations
# ===========================

print("\nAddition:", arr1 + 5)
print("Subtraction:", arr1 - 5)
print("Multiplication:", arr1 * 2)
print("Division:", arr1 / 2)
print("Square:", arr1 ** 2)
print("Square Root:", np.sqrt(arr1))

# ===========================
# Statistical Functions
# ===========================

print("\nSum:", np.sum(arr1))
print("Mean:", np.mean(arr1))
print("Median:", np.median(arr1))
print("Maximum:", np.max(arr1))
print("Minimum:", np.min(arr1))
print("Standard Deviation:", np.std(arr1))
print("Variance:", np.var(arr1))
```

    1D Array: [10 20 30 40 50]
    
    2D Array:
     [[1 2 3]
     [4 5 6]]
    
    Zeros Array:
    [[0. 0. 0.]
     [0. 0. 0.]]
    
    Ones Array:
    [[1. 1. 1.]
     [1. 1. 1.]
     [1. 1. 1.]]
    
    Identity Matrix:
    [[1. 0. 0. 0.]
     [0. 1. 0. 0.]
     [0. 0. 1. 0.]
     [0. 0. 0. 1.]]
    
    Array with Range:
    [ 1  2  3  4  5  6  7  8  9 10]
    
    Even Numbers:
    [ 2  4  6  8 10 12 14 16 18 20]
    
    Linearly Spaced Values:
    [ 0.   2.5  5.   7.5 10. ]
    
    Shape: (2, 3)
    Size: 6
    Dimensions: 2
    Data Type: int32
    
    Addition: [15 25 35 45 55]
    Subtraction: [ 5 15 25 35 45]
    Multiplication: [ 20  40  60  80 100]
    Division: [ 5. 10. 15. 20. 25.]
    Square: [ 100  400  900 1600 2500]
    Square Root: [3.16227766 4.47213595 5.47722558 6.32455532 7.07106781]
    
    Sum: 150
    Mean: 30.0
    Median: 30.0
    Maximum: 50
    Minimum: 10
    Standard Deviation: 14.142135623730951
    Variance: 200.0
    


```python

import numpy as np

# ===========================
# Creating Array for Indexing
# ===========================

arr1 = np.array([10, 20, 30, 40, 50])

# ===========================
# Indexing and Slicing
# ===========================

print("\nFirst Element:", arr1[0])
print("Last Element:", arr1[-1])
print("Elements from Index 1 to 3:", arr1[1:4])

# ===========================
# Reshaping Arrays
# ===========================

a = np.arange(1, 13)

print("\nOriginal Array:")
print(a)

print("\nReshaped to 3x4:")
print(a.reshape(3, 4))

# ===========================
# Array Concatenation
# ===========================

a = np.array([1, 2, 3])
b = np.array([4, 5, 6])

print("\nConcatenated Array:")
print(np.concatenate((a, b)))

# ===========================
# Sorting
# ===========================

arr = np.array([8, 3, 9, 1, 5])

print("\nOriginal:", arr)
print("Sorted:", np.sort(arr))

# ===========================
# Random Numbers
# ===========================

print("\nRandom Integers:")
print(np.random.randint(1, 100, 5))

print("\nRandom Decimal Numbers:")
print(np.random.rand(3))

# ===========================
# Matrix Operations
# ===========================

A = np.array([[1, 2],
              [3, 4]])

B = np.array([[5, 6],
              [7, 8]])

print("\nMatrix Addition:")
print(A + B)

print("\nMatrix Subtraction:")
print(A - B)

print("\nMatrix Multiplication:")
print(np.dot(A, B))

print("\nTranspose of Matrix A:")
print(A.T)

# ===========================
# Logical Operations
# ===========================

print("\nElements Greater Than 25:")
print(arr1 > 25)

print("\nElements Greater Than 25:")
print(arr1[arr1 > 25])

# ===========================
# Aggregate Operations
# ===========================

matrix = np.array([[2, 4, 6],
                   [8, 10, 12]])

print("\nRow-wise Sum:")
print(np.sum(matrix, axis=1))

print("\nColumn-wise Sum:")
print(np.sum(matrix, axis=0))
```

    
    First Element: 10
    Last Element: 50
    Elements from Index 1 to 3: [20 30 40]
    
    Original Array:
    [ 1  2  3  4  5  6  7  8  9 10 11 12]
    
    Reshaped to 3x4:
    [[ 1  2  3  4]
     [ 5  6  7  8]
     [ 9 10 11 12]]
    
    Concatenated Array:
    [1 2 3 4 5 6]
    
    Original: [8 3 9 1 5]
    Sorted: [1 3 5 8 9]
    
    Random Integers:
    [40 33 52 99 20]
    
    Random Decimal Numbers:
    [0.82348502 0.71207725 0.62683799]
    
    Matrix Addition:
    [[ 6  8]
     [10 12]]
    
    Matrix Subtraction:
    [[-4 -4]
     [-4 -4]]
    
    Matrix Multiplication:
    [[19 22]
     [43 50]]
    
    Transpose of Matrix A:
    [[1 3]
     [2 4]]
    
    Elements Greater Than 25:
    [False False  True  True  True]
    
    Elements Greater Than 25:
    [30 40 50]
    
    Row-wise Sum:
    [12 30]
    
    Column-wise Sum:
    [10 14 18]
    


```python
# Import Libraries
import pandas as pd
import seaborn as sns

# ===========================
# Load Titanic Dataset
# ===========================
df = sns.load_dataset("titanic")

# ===========================
# Display Data
# ===========================
print("First 5 Rows:")
print(df.head())

print("\nLast 5 Rows:")
print(df.tail())

print("\nRandom 5 Rows:")
print(df.sample(5))

# ===========================
# Dataset Information
# ===========================
print("\nShape of Dataset:")
print(df.shape)

print("\nNumber of Rows:")
print(df.shape[0])

print("\nNumber of Columns:")
print(df.shape[1])

print("\nColumn Names:")
print(df.columns)

print("\nData Types:")
print(df.dtypes)

print("\nDataset Information:")
df.info()

# ===========================
# Statistical Summary
# ===========================
print("\nStatistical Summary:")
print(df.describe())

print("\nSummary Including Categorical Columns:")
print(df.describe(include='all'))

# ===========================
# Missing Values
# ===========================
print("\nMissing Values:")
print(df.isnull().sum())

# ===========================
# Duplicate Values
# ===========================
print("\nDuplicate Rows:")
print(df.duplicated().sum())

# ===========================
# Unique Values
# ===========================
print("\nUnique Values in Each Column:")
print(df.nunique())

print("\nUnique Passenger Classes:")
print(df["class"].unique())


```

    First 5 Rows:
       survived  pclass     sex   age  sibsp  parch     fare embarked  class  \
    0         0       3    male  22.0      1      0   7.2500        S  Third   
    1         1       1  female  38.0      1      0  71.2833        C  First   
    2         1       3  female  26.0      0      0   7.9250        S  Third   
    3         1       1  female  35.0      1      0  53.1000        S  First   
    4         0       3    male  35.0      0      0   8.0500        S  Third   
    
         who  adult_male deck  embark_town alive  alone  
    0    man        True  NaN  Southampton    no  False  
    1  woman       False    C    Cherbourg   yes  False  
    2  woman       False  NaN  Southampton   yes   True  
    3  woman       False    C  Southampton   yes  False  
    4    man        True  NaN  Southampton    no   True  
    
    Last 5 Rows:
         survived  pclass     sex   age  sibsp  parch   fare embarked   class  \
    886         0       2    male  27.0      0      0  13.00        S  Second   
    887         1       1  female  19.0      0      0  30.00        S   First   
    888         0       3  female   NaN      1      2  23.45        S   Third   
    889         1       1    male  26.0      0      0  30.00        C   First   
    890         0       3    male  32.0      0      0   7.75        Q   Third   
    
           who  adult_male deck  embark_town alive  alone  
    886    man        True  NaN  Southampton    no   True  
    887  woman       False    B  Southampton   yes   True  
    888  woman       False  NaN  Southampton    no  False  
    889    man        True    C    Cherbourg   yes   True  
    890    man        True  NaN   Queenstown    no   True  
    
    Random 5 Rows:
         survived  pclass     sex   age  sibsp  parch      fare embarked   class  \
    656         0       3    male   NaN      0      0    7.8958        S   Third   
    395         0       3    male  22.0      0      0    7.7958        S   Third   
    312         0       2  female  26.0      1      1   26.0000        S  Second   
    316         1       2  female  24.0      1      0   26.0000        S  Second   
    311         1       1  female  18.0      2      2  262.3750        C   First   
    
           who  adult_male deck  embark_town alive  alone  
    656    man        True  NaN  Southampton    no   True  
    395    man        True  NaN  Southampton    no   True  
    312  woman       False  NaN  Southampton    no  False  
    316  woman       False  NaN  Southampton   yes  False  
    311  woman       False    B    Cherbourg   yes  False  
    
    Shape of Dataset:
    (891, 15)
    
    Number of Rows:
    891
    
    Number of Columns:
    15
    
    Column Names:
    Index(['survived', 'pclass', 'sex', 'age', 'sibsp', 'parch', 'fare',
           'embarked', 'class', 'who', 'adult_male', 'deck', 'embark_town',
           'alive', 'alone'],
          dtype='object')
    
    Data Types:
    survived          int64
    pclass            int64
    sex              object
    age             float64
    sibsp             int64
    parch             int64
    fare            float64
    embarked         object
    class          category
    who              object
    adult_male         bool
    deck           category
    embark_town      object
    alive            object
    alone              bool
    dtype: object
    
    Dataset Information:
    <class 'pandas.core.frame.DataFrame'>
    RangeIndex: 891 entries, 0 to 890
    Data columns (total 15 columns):
     #   Column       Non-Null Count  Dtype   
    ---  ------       --------------  -----   
     0   survived     891 non-null    int64   
     1   pclass       891 non-null    int64   
     2   sex          891 non-null    object  
     3   age          714 non-null    float64 
     4   sibsp        891 non-null    int64   
     5   parch        891 non-null    int64   
     6   fare         891 non-null    float64 
     7   embarked     889 non-null    object  
     8   class        891 non-null    category
     9   who          891 non-null    object  
     10  adult_male   891 non-null    bool    
     11  deck         203 non-null    category
     12  embark_town  889 non-null    object  
     13  alive        891 non-null    object  
     14  alone        891 non-null    bool    
    dtypes: bool(2), category(2), float64(2), int64(4), object(5)
    memory usage: 80.7+ KB
    
    Statistical Summary:
             survived      pclass         age       sibsp       parch        fare
    count  891.000000  891.000000  714.000000  891.000000  891.000000  891.000000
    mean     0.383838    2.308642   29.699118    0.523008    0.381594   32.204208
    std      0.486592    0.836071   14.526497    1.102743    0.806057   49.693429
    min      0.000000    1.000000    0.420000    0.000000    0.000000    0.000000
    25%      0.000000    2.000000   20.125000    0.000000    0.000000    7.910400
    50%      0.000000    3.000000   28.000000    0.000000    0.000000   14.454200
    75%      1.000000    3.000000   38.000000    1.000000    0.000000   31.000000
    max      1.000000    3.000000   80.000000    8.000000    6.000000  512.329200
    
    Summary Including Categorical Columns:
              survived      pclass   sex         age       sibsp       parch  \
    count   891.000000  891.000000   891  714.000000  891.000000  891.000000   
    unique         NaN         NaN     2         NaN         NaN         NaN   
    top            NaN         NaN  male         NaN         NaN         NaN   
    freq           NaN         NaN   577         NaN         NaN         NaN   
    mean      0.383838    2.308642   NaN   29.699118    0.523008    0.381594   
    std       0.486592    0.836071   NaN   14.526497    1.102743    0.806057   
    min       0.000000    1.000000   NaN    0.420000    0.000000    0.000000   
    25%       0.000000    2.000000   NaN   20.125000    0.000000    0.000000   
    50%       0.000000    3.000000   NaN   28.000000    0.000000    0.000000   
    75%       1.000000    3.000000   NaN   38.000000    1.000000    0.000000   
    max       1.000000    3.000000   NaN   80.000000    8.000000    6.000000   
    
                  fare embarked  class  who adult_male deck  embark_town alive  \
    count   891.000000      889    891  891        891  203          889   891   
    unique         NaN        3      3    3          2    7            3     2   
    top            NaN        S  Third  man       True    C  Southampton    no   
    freq           NaN      644    491  537        537   59          644   549   
    mean     32.204208      NaN    NaN  NaN        NaN  NaN          NaN   NaN   
    std      49.693429      NaN    NaN  NaN        NaN  NaN          NaN   NaN   
    min       0.000000      NaN    NaN  NaN        NaN  NaN          NaN   NaN   
    25%       7.910400      NaN    NaN  NaN        NaN  NaN          NaN   NaN   
    50%      14.454200      NaN    NaN  NaN        NaN  NaN          NaN   NaN   
    75%      31.000000      NaN    NaN  NaN        NaN  NaN          NaN   NaN   
    max     512.329200      NaN    NaN  NaN        NaN  NaN          NaN   NaN   
    
           alone  
    count    891  
    unique     2  
    top     True  
    freq     537  
    mean     NaN  
    std      NaN  
    min      NaN  
    25%      NaN  
    50%      NaN  
    75%      NaN  
    max      NaN  
    
    Missing Values:
    survived         0
    pclass           0
    sex              0
    age            177
    sibsp            0
    parch            0
    fare             0
    embarked         2
    class            0
    who              0
    adult_male       0
    deck           688
    embark_town      2
    alive            0
    alone            0
    dtype: int64
    
    Duplicate Rows:
    107
    
    Unique Values in Each Column:
    survived         2
    pclass           3
    sex              2
    age             88
    sibsp            7
    parch            7
    fare           248
    embarked         3
    class            3
    who              3
    adult_male       2
    deck             7
    embark_town      3
    alive            2
    alone            2
    dtype: int64
    
    Unique Passenger Classes:
    ['Third', 'First', 'Second']
    Categories (3, object): ['First', 'Second', 'Third']
    


```python

```
