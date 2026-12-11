# Use LBs implemented in this library
To experiment with LBs and Elastic Measures implemented in this package, simply import the two scripts and run correspondng elastic measure/LB as shown in example below, where we compute the DTW distance between two arbitrary time series and use `lb_keogh` and `glb_dtw` to compute the lower boud of DTW distance.

Note that Elastic Measures in `ElasticMeasures.py` and LBs implemented in `LB.py` expect a time series to be formatted as a 1D `numpy` array. 

```python
import numpy as np
import ElasticMeasures
import LB

ts_x = np.array([3, 4, 8, 4, 15, 10, 3, 14])
ts_y = np.array([4, 8, 12, 19, 23, 7, 2, 9])

dtw_dist = ElasticMeasures.dtw(ts_x, ts_y, w = 2)
lb_keogh_dist = LB.lb_keogh(ts_x, ts_y, w = 2)
glb_dtw_dist = LB.glb_dtw(ts_x, ts_y, w = 2)

print("DTW Distance: ", dtw_dist)
print("LB_Keogh Distance: ", lb_keogh_dist)
print("GLB_DTW Distance: ", glb_dtw_dist)
```

Output:
```python
DTW Distance:  11.874342087037917
LB_Keogh Distance:  5.916079783099616
GLB_DTW Distance:  10.344080432788601
```

# Use Elastic Measures and LBs in 1-NN Classification
## Naive 1-NN Search
```python
class Bounded1NN(object):

    def __init__(self, metric, lb = True, constraint = None, w = 1, epsilon = 0.2, m = 0, g = 0.3, c =0.5, lamb =1, nu = 0.0001, timesx = None, timesy = None, p = 5, r = 1):
        self.metric = metric
        self.w = w
        self.epsilon = epsilon
        self.constraint = constraint
        

    def fit(self, X, Xlabel):

        self.X = X
        self.Xlabel = Xlabel
    
    def predict(self, Y):
        pruned = 0
        test_class = np.zeros(Y.shape[0])
        window = self.w * Y.shape[1]
        
        if self.lb == True: 
            for idx_y, y in enumerate(Y):
                best_so_far = float('inf')
                lb_list = np.zeros(self.X.shape[0])
                
                    lb_dist = glb_dtw(x, y, w)

                    lb_list[idx_x] = lb_dist

                ordering = np.argsort(lb_list)

                self.X = self.X[ordering]
                self.Xlabel = self.Xlabel[ordering]
                lb_list = lb_list[ordering]
                
                for idx_x, x in enumerate(self.X):

                    lb_dist = lb_list[idx_x]

                    if lb_dist < best_so_far:

                        if self.metric == "GLB_DTW": 
                            actual_dist = dtw(x, y, window)

                        if actual_dist < best_so_far:
                            best_so_far = actual_dist
                            test_class[idx_y] = self.Xlabel[idx_x]
                    
                    if lb_dist > best_so_far:
                        pruned += 1
                    
        pruning_power = pruned / (Y.shape[0] * self.X.shape[0])
            
        
        return test_class, pruning_power

```


## Use Pre-processing to accelerate 1-NN

```python
class Bounded1NN(object):

    def __init__(self, metric, lb = True, constraint = None, w = 1, epsilon = 0.2, m = 0, g = 0.3, c =0.5, lamb =1, nu = 0.0001, timesx = None, timesy = None, p = 5, r = 1):
        self.metric = metric
        self.w = w
        self.epsilon = epsilon
        self.constraint = constraint
        

    def fit(self, X, Xlabel):

        self.X = X
        self.Xlabel = Xlabel

    def predict(self, Y):
        pruned = 0
        test_class = np.zeros(Y.shape[0])
        window = self.w * Y.shape[1]
        window = matlab_round(window)
        
        if self.lb == True: 
            self.XUE, self.XLE = make_envelopes(self.X, window)
            self.YUE, self.YLE = make_envelopes(Y, window)
            for idx_y, y in enumerate(Y):
                best_so_far = float('inf')
                lb_list = np.zeros(self.X.shape[0])
                
                    lb_dist = glb_dtw(x, y, self.YUE[idx_y], self.YLE[idx_y],  self.XUE[idx_x], self.XLE[idx_x])

                    lb_list[idx_x] = lb_dist

                ordering = np.argsort(lb_list)

                self.X = self.X[ordering]
                self.Xlabel = self.Xlabel[ordering]
                lb_list = lb_list[ordering]
                
                self.XUE = self.XUE[ordering]
                self.XLE = self.XLE[ordering]


                for idx_x, x in enumerate(self.X):

                    lb_dist = lb_list[idx_x]

                    if lb_dist < best_so_far:

                        if self.metric == "GLB_DTW": 
                            actual_dist = dtw(x, y, window, self.constraint)

                        if actual_dist < best_so_far:
                            best_so_far = actual_dist
                            test_class[idx_y] = self.Xlabel[idx_x]
                    
                    if lb_dist > best_so_far:
                        pruned += 1
                    
        pruning_power = pruned / (Y.shape[0] * self.X.shape[0])
            
        
        return test_class, pruning_power
```



### Use LBs for 1-NN Classification
```python
>>> from LB import Bounded1NN
>>> model = Bounded1NN(metric = 'lcss', lb = True)
>>> model.fit(Coffee_train_X, Coffee_train_y)
>>> predicted_label = model.predict(Coffee_test_X)
>>> print('predicted_label: ', predicted_label)

>>> lb_predict:  [0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 1. 0. 0. 0. 0. 0. 0. 0. 0. 0.]
```
