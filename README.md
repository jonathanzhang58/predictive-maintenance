
# Predictive Maintenance with NASA C-MAPSS Dataset


The following notebook uses time-series data from NASA on their engines. It does the following: 

1. Computes the failure cycle 
2. Creates baseline scores to beat based on max and avg z-score deviations
3. Trains xgboost classifier to predict both the number of remaining cycles (regression), and if the engine will fail in the next N cycles (classification)
4. Evaluates using PR-AUC
5. Assuming FN is 10x more costly than TP, computes estimated maintenance cost/money saved compared to baseline

## Setup
Run the following: 
```
import kagglehub

# Download latest version
path = kagglehub.dataset_download("palbha/cmapss-jet-engine-simulated-data")

print("Path to dataset files:", path)
```
Move the ``cmapss-jet-engine-simulated-data`` folder into the wd. Run the notebook. 

If desired, the following variables can be changed to experiment around. 

1. ``SELECT_FD``: determines the data subset to be used
2. ``HORIZON``: $N$ such that the classifier predicts a failure in the next $N$ cycles. 
3. ``C_FP``, ``C_FN``: The relative costs of a false positive (extra maintenance) or a false negative (engine failure) for cost analysis. 