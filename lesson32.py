#dummifying
import pandas as pd
colors = pd.DataFrame({'color':['blue','red']})
print(colors)
dummies = pd .get_dummies(colors,drop_first=True)
print(dummies)
