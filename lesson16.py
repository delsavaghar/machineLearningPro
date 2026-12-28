#scale
'''The standardization method uses this formula:
z = (x - u) / s
Where z is the new value, x is the original value,
u is the mean and s is the standard deviation.'''

import pandas
from sklearn import linear_model
from sklearn.preprocessing import StandardScaler
scale = StandardScaler()

df = pandas.read_csv("data.csv")

X = df[['Weight', 'Volume']]

scaledX = scale.fit_transform(X)

print(scaledX)