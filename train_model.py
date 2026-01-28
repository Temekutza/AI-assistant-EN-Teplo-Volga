"""
Train ML models for heat consumption prediction.
Supports both lightweight (XGBoost) and deep learning (PyTorch) models.
"""
import os
import sys
import time
from typing import Dict, Any


def _ensure_local_lib() -> None:
    """Add local .venv_lib to sys.path if present."""
    root = os.path.dirname(os.path.abspath(__file__))
    local_lib = os.path.join(root, ".venv_lib")
    if os.path.isdir(local_lib) and local_lib not in sys.path:
        sys.path.insert(0, local_lib)


_ensure_local_lib()

import numpy as np
import joblib
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

try:
    import torch
    import torch.nn as nn
    import torch.optim as optim
    from torch.utils.data import TensorDataset, DataLoader
    TORCH_AVAILABLE = True
except ImportError:
    TORCH_AVAILABLE = False
    print("Warning: PyTorch not available. Will use XGBoost only.")

try:
    import xgboost as xgb
    XGBOOST_AVAILABLE = True
except ImportError:
    XGBOOST_AVAILABLE = False
    print("Warning: XGBoost not available.")


if TORCH_AVAILABLE:
    class FeedForwardNN(nn.Module):
        """
        Simple feed-forward neural network for regression.
        Optimized for RTX 4070 Ti (works great on GPU).
        """
        def __init__(self, input_dim: int, hidden_dims: list = [256, 128, 64, 32]):
            super().__init__()
            layers = []
            prev_dim = input_dim
            
            for hidden_dim in hidden_dims:
                layers.append(nn.Linear(prev_dim, hidden_dim))
                layers.append(nn.BatchNorm1d(hidden_dim))
                layers.append(nn.ReLU())
                layers.append(nn.Dropout(0.2))
                prev_dim = hidden_dim
            
            layers.append(nn.Linear(prev_dim, 1))
            self.network = nn.Sequential(*layers)
        
        def forward(self, x):
            return self.network(x).squeeze()
else:
    FeedForwardNN = None


def train_pytorch_model(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    epochs: int = 100,
    batch_size: int = 256,
    learning_rate: float = 0.001,
    device: str = None,
) -> Any:
    """
    Train PyTorch model with GPU acceleration.
    """
    if not TORCH_AVAILABLE:
        raise RuntimeError("PyTorch not available")
    
    # Auto-detect device
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Using device: {device}")
    
    # Prepare data
    X_train_t = torch.FloatTensor(X_train)
    y_train_t = torch.FloatTensor(y_train)
    X_val_t = torch.FloatTensor(X_val)
    y_val_t = torch.FloatTensor(y_val)
    
    train_dataset = TensorDataset(X_train_t, y_train_t)
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    
    # Initialize model
    model = FeedForwardNN(input_dim=X_train.shape[1]).to(device)
    criterion = nn.MSELoss()
    optimizer = optim.Adam(model.parameters(), lr=learning_rate)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, patience=5, factor=0.5)
    
    # Training loop
    best_val_loss = float("inf")
    patience_counter = 0
    patience = 15
    
    print("\nTraining PyTorch model...")
    for epoch in range(epochs):
        model.train()
        train_loss = 0.0
        
        for batch_X, batch_y in train_loader:
            batch_X, batch_y = batch_X.to(device), batch_y.to(device)
            
            optimizer.zero_grad()
            outputs = model(batch_X)
            loss = criterion(outputs, batch_y)
            loss.backward()
            optimizer.step()
            
            train_loss += loss.item()
        
        train_loss /= len(train_loader)
        
        # Validation
        model.eval()
        with torch.no_grad():
            X_val_device = X_val_t.to(device)
            y_val_device = y_val_t.to(device)
            val_outputs = model(X_val_device)
            val_loss = criterion(val_outputs, y_val_device).item()
        
        scheduler.step(val_loss)
        
        if (epoch + 1) % 10 == 0:
            print(f"Epoch {epoch+1}/{epochs} - Train Loss: {train_loss:.6f}, Val Loss: {val_loss:.6f}")
        
        # Early stopping
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            patience_counter = 0
            torch.save(model.state_dict(), "models/pytorch_model_best.pth")
        else:
            patience_counter += 1
            if patience_counter >= patience:
                print(f"Early stopping at epoch {epoch+1}")
                break
    
    # Load best model
    model.load_state_dict(torch.load("models/pytorch_model_best.pth"))
    return model


def train_xgboost_model(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
) -> Any:
    """
    Train XGBoost model (lightweight, CPU-friendly alternative).
    """
    if not XGBOOST_AVAILABLE:
        raise RuntimeError("XGBoost not available")
    
    print("\nTraining XGBoost model...")
    
    # Check for GPU availability
    use_gpu = TORCH_AVAILABLE and torch.cuda.is_available()
    
    model = xgb.XGBRegressor(
        n_estimators=500,
        learning_rate=0.05,
        max_depth=7,
        subsample=0.8,
        colsample_bytree=0.8,
        random_state=42,
        tree_method="gpu_hist" if use_gpu else "hist",  # GPU acceleration
        gpu_id=0 if use_gpu else None,
        early_stopping_rounds=30,
    )
    
    model.fit(
        X_train,
        y_train,
        eval_set=[(X_val, y_val)],
        verbose=50,
    )
    
    joblib.dump(model, "models/xgboost_model.pkl")
    return model


def evaluate_model(model, X_test: np.ndarray, y_test: np.ndarray, model_type: str = "pytorch") -> Dict[str, float]:
    """
    Evaluate model on test set.
    """
    if model_type == "pytorch":
        device = "cuda" if torch.cuda.is_available() else "cpu"
        model.eval()
        with torch.no_grad():
            X_test_t = torch.FloatTensor(X_test).to(device)
            y_pred = model(X_test_t).cpu().numpy()
    else:
        y_pred = model.predict(X_test)
    
    mae = mean_absolute_error(y_test, y_pred)
    mse = mean_squared_error(y_test, y_pred)
    rmse = np.sqrt(mse)
    r2 = r2_score(y_test, y_pred)
    
    return {
        "MAE": mae,
        "MSE": mse,
        "RMSE": rmse,
        "R2": r2,
    }


def main():
    """Main training pipeline."""
    print("=" * 60)
    print("Model Training Pipeline")
    print("=" * 60)
    
    # Load processed data
    print("\n[1/3] Loading processed data...")
    X_train = np.load("data/processed/X_train.npy")
    X_val = np.load("data/processed/X_val.npy")
    X_test = np.load("data/processed/X_test.npy")
    y_train = np.load("data/processed/y_train.npy")
    y_val = np.load("data/processed/y_val.npy")
    y_test = np.load("data/processed/y_test.npy")
    
    print(f"Train: X={X_train.shape}, y={y_train.shape}")
    print(f"Val:   X={X_val.shape}, y={y_val.shape}")
    print(f"Test:  X={X_test.shape}, y={y_test.shape}")
    
    # Train models
    print("\n[2/3] Training models...")
    os.makedirs("models", exist_ok=True)
    
    results = {}
    
    # Train PyTorch model (recommended for GPU)
    if TORCH_AVAILABLE:
        print("\n--- PyTorch Deep Learning Model ---")
        start = time.time()
        pytorch_model = train_pytorch_model(X_train, y_train, X_val, y_val, epochs=100)
        train_time = time.time() - start
        print(f"Training completed in {train_time:.2f}s")
        
        print("\n[3/3] Evaluating PyTorch model...")
        results["pytorch"] = evaluate_model(pytorch_model, X_test, y_test, model_type="pytorch")
    
    # Train XGBoost model (lighter alternative)
    if XGBOOST_AVAILABLE:
        print("\n--- XGBoost Model ---")
        start = time.time()
        xgb_model = train_xgboost_model(X_train, y_train, X_val, y_val)
        train_time = time.time() - start
        print(f"Training completed in {train_time:.2f}s")
        
        print("\n[3/3] Evaluating XGBoost model...")
        results["xgboost"] = evaluate_model(xgb_model, X_test, y_test, model_type="xgboost")
    
    # Print results
    print("\n" + "=" * 60)
    print("Evaluation Results")
    print("=" * 60)
    
    for model_name, metrics in results.items():
        print(f"\n{model_name.upper()} Model:")
        for metric_name, value in metrics.items():
            print(f"  {metric_name}: {value:.6f}")
    
    print("\n" + "=" * 60)
    print("Training complete!")
    print("=" * 60)
    print("\nModels saved to:")
    print("  - models/pytorch_model_best.pth (PyTorch)")
    print("  - models/xgboost_model.pkl (XGBoost)")


if __name__ == "__main__":
    main()
