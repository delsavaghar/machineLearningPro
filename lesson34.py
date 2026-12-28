#k-means: unsupervised
''' 
this algorithm iteratively divides 
data points into K  clusters by minimizing
the variance in each cluster.

the elbow method lets us grph the interia
(a distance-baced metric) and visulize the 
point at which it starts decreasing linearly.
this point is referred to as the 'elbow' and is a
good estimate for the best value for K based on
our data.
'''

import matplotlib.pyplot as plt
x=[4,5,1,4,3,11,14,6,10,12]
y=[21,19,24,17,16,25,24,22,21,21]
plt.scatter(x,y)
plt.show()