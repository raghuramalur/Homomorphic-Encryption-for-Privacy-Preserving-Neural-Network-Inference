# train_breast_cancer_model.py

import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split, KFold
from sklearn.preprocessing import StandardScaler
from torch.utils.data import TensorDataset, DataLoader
import joblib
import numpy as np

# Import the model from our new model.py file
from model import FCN

def train_and_evaluate():
    """
    This function loads the breast cancer dataset, trains a crypto-friendly
    Fully Connected Network using K-Fold cross-validation, and saves the
    final trained model and the data scaler.
    """
    # --- 1. Load and preprocess dataset ---
    print("Loading and preprocessing data...")
    data = load_breast_cancer()
    X = data.data
    y = data.target

    # We split the data once to create a final, unseen test set
    X_train_full, _, y_train_full, _ = train_test_split(X, y, test_size=0.2, random_state=42)

    # Scale the data
    scaler = StandardScaler()
    X_train_full = scaler.fit_transform(X_train_full)
    print("Data loaded and scaled.")

    # --- 2. Training with K-Fold Cross-Validation ---
    print("\nStarting training with 5-Fold Cross-Validation...")
    kf = KFold(n_splits=5, shuffle=True, random_state=42)
    fold_accuracies = []

    # Final model will be trained on all data after cross-validation
    final_model = FCN()
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(final_model.parameters(), lr=0.001)

    for fold, (train_index, val_index) in enumerate(kf.split(X_train_full)):
        print(f"--- FOLD {fold+1}/5 ---")
        X_train, X_val = X_train_full[train_index], X_train_full[val_index]
        y_train, y_val = y_train_full[train_index], y_train_full[val_index]

        # Convert to PyTorch tensors
        X_train_tensor = torch.tensor(X_train, dtype=torch.float32)
        y_train_tensor = torch.tensor(y_train, dtype=torch.long)
        X_val_tensor = torch.tensor(X_val, dtype=torch.float32)
        y_val_tensor = torch.tensor(y_val, dtype=torch.long)

        train_dataset = TensorDataset(X_train_tensor, y_train_tensor)
        train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True)

        # Re-initialize model for each fold to train from scratch
        model = FCN()
        optimizer_fold = optim.Adam(model.parameters(), lr=0.001)
        criterion_fold = nn.CrossEntropyLoss()

        # Training loop
        for epoch in range(10): # 10 epochs for each fold
            for features, labels in train_loader:
                outputs = model(features)
                loss = criterion_fold(outputs, labels)

                optimizer_fold.zero_grad()
                loss.backward()
                optimizer_fold.step()

        # Evaluation for the fold
        with torch.no_grad():
            val_outputs = model(X_val_tensor)
            _, predicted = torch.max(val_outputs.data, 1)
            correct = (predicted == y_val_tensor).sum().item()
            accuracy = 100 * correct / len(y_val_tensor)
            fold_accuracies.append(accuracy)
            print(f"Validation Accuracy for Fold {fold+1}: {accuracy:.2f}%")

    print(f"\nAverage Cross-Validation Accuracy: {np.mean(fold_accuracies):.2f}%")

    # --- 3. Final Training on all data ---
    print("\nTraining final model on all training data...")
    full_train_dataset = TensorDataset(torch.tensor(X_train_full, dtype=torch.float32),
                                       torch.tensor(y_train_full, dtype=torch.long))
    full_train_loader = DataLoader(full_train_dataset, batch_size=32, shuffle=True)

    for epoch in range(15): # Train for a bit longer on the full dataset
        for features, labels in full_train_loader:
            outputs = final_model(features)
            loss = criterion(outputs, labels)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        print(f"Final Training Epoch [{epoch+1}/15], Loss: {loss.item():.4f}")


    # --- 4. Save model and scaler ---
    torch.save(final_model.state_dict(), "breast_cancer_model.pth")
    joblib.dump(scaler, "scaler.save")
    print("\n✅ Final model and scaler saved successfully!")

if __name__ == '__main__':
    train_and_evaluate()