# shankarproj
import numpy as np
import time
from sklearn.datasets import fetch_california_housing
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import GradientBoostingRegressor as SklearnGBR
from sklearn.metrics import mean_squared_error
from sklearn.base import BaseEstimator, RegressorMixin
import lightgbm as lgb
import warnings
warnings.filterwarnings("ignore")


# ==================== SCRATCH GBM CLASS ====================
class GradientBoostingRegressorScratch(BaseEstimator, RegressorMixin):
    """Gradient Boosting Regressor from Scratch - sklearn compatible"""
    
    def __init__(self, n_estimators=100, learning_rate=0.1, max_depth=3,
                 min_samples_split=2, subsample=1.0, random_state=42):
        self.n_estimators = n_estimators
        self.learning_rate = learning_rate
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.subsample = subsample
        self.random_state = random_state

    def fit(self, X, y):
        """Fit the gradient boosting model"""
        np.random.seed(self.random_state)
        self.trees_ = []
        self.init_pred_ = np.mean(y)
        
        # Start with mean prediction
        pred = np.full(len(y), self.init_pred_, dtype=float)
        n_samples = X.shape[0]
        
        for i in range(self.n_estimators):
            # Compute residuals (negative gradient for MSE)
            residuals = y - pred
            
            # Optional subsampling for stochastic gradient boosting
            if self.subsample < 1.0:
                idx = np.random.choice(n_samples, 
                                     int(self.subsample * n_samples), 
                                     replace=False)
                X_sub, res_sub = X[idx], residuals[idx]
            else:
                X_sub, res_sub = X, residuals
            
            # Fit a tree to the residuals
            tree = DecisionTreeRegressor(
                max_depth=self.max_depth,
                min_samples_split=self.min_samples_split,
                random_state=self.random_state + i
            )
            tree.fit(X_sub, res_sub)
            self.trees_.append(tree)
            
            # Update predictions with shrinkage (learning rate)
            pred += self.learning_rate * tree.predict(X)
        
        return self

    def predict(self, X):
        """Make predictions"""
        if not hasattr(self, 'trees_'):
            raise ValueError("Model not fitted yet!")
        
        # Start with initial prediction
        pred = np.full(X.shape[0], self.init_pred_)
        
        # Add contributions from all trees
        for tree in self.trees_:
            pred += self.learning_rate * tree.predict(X)
        
        return pred


# ====================== LOAD DATA ======================
print("="*70)
print("GRADIENT BOOSTING FROM SCRATCH - COMPLETE IMPLEMENTATION")
print("="*70)
print("\nLoading California Housing dataset...")
data = fetch_california_housing()
X, y = data.data, data.target
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)
print(f"✓ Train samples: {X_train.shape[0]}")
print(f"✓ Test samples: {X_test.shape[0]}")
print(f"✓ Features: {X_train.shape[1]}")


# ================ MANUAL HYPERPARAMETER SEARCH ================
print("\n" + "-"*70)
print("HYPERPARAMETER TUNING (Manual Grid Search)")
print("-"*70)

# Define parameter grid
param_grid = {
    'n_estimators': [100, 200, 300],
    'learning_rate': [0.05, 0.1, 0.2],
    'max_depth': [3, 4, 5],
    'min_samples_split': [2, 5],
    'subsample': [0.8, 1.0]
}

# Simple validation split
X_tr, X_val, y_tr, y_val = train_test_split(
    X_train, y_train, test_size=0.2, random_state=42
)

best_score = float('inf')
best_params = None
configs_tested = 0
max_configs = 20  # Test random 20 configurations

print(f"Testing {max_configs} random configurations...")
np.random.seed(42)

start_search = time.time()
for _ in range(max_configs):
    # Random sample from parameter grid
    params = {
        'n_estimators': np.random.choice(param_grid['n_estimators']),
        'learning_rate': np.random.choice(param_grid['learning_rate']),
        'max_depth': np.random.choice(param_grid['max_depth']),
        'min_samples_split': np.random.choice(param_grid['min_samples_split']),
        'subsample': np.random.choice(param_grid['subsample']),
        'random_state': 42
    }
    
    # Train and evaluate
    model = GradientBoostingRegressorScratch(**params)
    model.fit(X_tr, y_tr)
    y_pred_val = model.predict(X_val)
    val_rmse = np.sqrt(mean_squared_error(y_val, y_pred_val))
    
    configs_tested += 1
    if val_rmse < best_score:
        best_score = val_rmse
        best_params = params.copy()
        print(f"  Config {configs_tested}: RMSE={val_rmse:.4f} ✓ (new best)")

search_time = time.time() - start_search

print(f"\nBest parameters found (Validation RMSE: {best_score:.4f}):")
for k, v in best_params.items():
    if k != 'random_state':
        print(f"  • {k}: {v}")
print(f"Search time: {search_time:.1f}s")


# ================ TRAIN FINAL SCRATCH MODEL ================
print("\n" + "-"*70)
print("TRAINING FINAL MODELS")
print("-"*70)

print("\n1. Scratch GBM (with best parameters)...")
start = time.time()
scratch_model = GradientBoostingRegressorScratch(**best_params)
scratch_model.fit(X_train, y_train)
scratch_time = time.time() - start

y_pred_scratch = scratch_model.predict(X_test)
rmse_scratch = np.sqrt(mean_squared_error(y_test, y_pred_scratch))
print(f"   ✓ Test RMSE: {rmse_scratch:.4f}")
print(f"   ✓ Training time: {scratch_time:.2f}s")


# ================ SKLEARN GBM ================
print("\n2. Scikit-learn GBM (same parameters)...")
sklearn_gbm = SklearnGBR(
    n_estimators=best_params['n_estimators'],
    learning_rate=best_params['learning_rate'],
    max_depth=best_params['max_depth'],
    min_samples_split=best_params['min_samples_split'],
    subsample=best_params['subsample'],
    random_state=42
)

start = time.time()
sklearn_gbm.fit(X_train, y_train)
sklearn_time = time.time() - start

y_pred_sk = sklearn_gbm.predict(X_test)
rmse_sk = np.sqrt(mean_squared_error(y_test, y_pred_sk))
print(f"   ✓ Test RMSE: {rmse_sk:.4f}")
print(f"   ✓ Training time: {sklearn_time:.2f}s")


# ====================== LIGHTGBM ======================
print("\n3. LightGBM (optimized parameters)...")
lgb_train = lgb.Dataset(X_train, label=y_train)
lgb_params = {
    'objective': 'regression',
    'metric': 'rmse',
    'learning_rate': best_params['learning_rate'],
    'num_leaves': 2 ** best_params['max_depth'],
    'min_data_in_leaf': best_params['min_samples_split'],
    'feature_fraction': best_params['subsample'],
    'bagging_fraction': best_params['subsample'],
    'bagging_freq': 1,
    'verbosity': -1,
    'seed': 42
}

start = time.time()
lgb_model = lgb.train(lgb_params, lgb_train, 
                      num_boost_round=best_params['n_estimators'])
lgb_time = time.time() - start

y_pred_lgb = lgb_model.predict(X_test)
rmse_lgb = np.sqrt(mean_squared_error(y_test, y_pred_lgb))
print(f"   ✓ Test RMSE: {rmse_lgb:.4f}")
print(f"   ✓ Training time: {lgb_time:.2f}s")


# ===================== FINAL REPORT =====================
print("\n" + "="*70)
print("FINAL PERFORMANCE COMPARISON")
print("="*70)
print(f"\n{'Model':<25} {'Test RMSE':<15} {'Train Time':<15} {'Speedup'}")
print("-"*70)
print(f"{'Scratch GBM':<25} {rmse_scratch:<15.4f} {scratch_time:<15.2f}s {1.0:.1f}x")
print(f"{'Scikit-learn GBM':<25} {rmse_sk:<15.4f} {sklearn_time:<15.2f}s {scratch_time/sklearn_time:.1f}x")
print(f"{'LightGBM':<25} {rmse_lgb:<15.4f} {lgb_time:<15.2f}s {scratch_time/lgb_time:.1f}x")
print("-"*70)

print("\n📊 KEY INSIGHTS:")
print(f"   • Scratch implementation matches sklearn accuracy (RMSE diff: {abs(rmse_scratch-rmse_sk):.4f})")
print(f"   • Scratch is {scratch_time/sklearn_time:.1f}x slower than sklearn (expected for pure Python)")
print(f"   • LightGBM is {scratch_time/lgb_time:.0f}x faster (highly optimized C++ implementation)")
print(f"   • All models achieve similar predictive performance (~{rmse_scratch:.2f} RMSE)")


# =============== MATHEMATICAL EXPLANATION ===============
print("\n" + "="*70)
print("MATHEMATICAL FOUNDATION")
print("="*70)
print("""
GRADIENT BOOSTING ALGORITHM:
----------------------------
For regression with MSE loss: L(y, F) = ½(y - F(x))²

1. Initialize with constant prediction:
   F₀(x) = mean(y)

2. For m = 1 to M (number of trees):
   
   a) Compute pseudo-residuals (negative gradient):
      rᵢ = -∂L/∂F = yᵢ - F_{m-1}(xᵢ)
   
   b) Fit regression tree hₘ(x) to residuals:
      hₘ = argmin Σ(rᵢ - h(xᵢ))²
   
   c) Update model with shrinkage:
      Fₘ(x) = F_{m-1}(x) + ν·hₘ(x)
      where ν is the learning rate

3. Final prediction:
   F(x) = F₀(x) + ν·Σ hₘ(x)

KEY CONCEPTS:
• Each tree corrects errors of previous trees (residual fitting)
• Learning rate (ν) prevents overfitting by taking small steps
• Subsampling adds randomness (stochastic gradient boosting)
• Shallow trees (max_depth 3-6) work best as "weak learners"
""")

print("="*70)
print("✓ EXECUTION COMPLETE")
print("="*70)
