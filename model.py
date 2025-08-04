# model.py

import torch.nn as nn

class Square(nn.Module):
    """
    A custom activation function that squares the input.
    This is used because it's a polynomial function, which is
    compatible with homomorphic encryption schemes like CKKS.
    """
    def forward(self, x):
        return x * x

class FCN(nn.Module):
    """
    Defines a deeper Fully Connected Network (FCN) architecture.
    This model has an additional hidden layer for potentially better accuracy.
    """
    def __init__(self):
        super(FCN, self).__init__()
        self.net = nn.Sequential(
            # Layer 1: Takes 30 features, outputs 128
            nn.Linear(30, 128),
            Square(),
            # Layer 2: New hidden layer, takes 128 features, outputs 64
            nn.Linear(128, 64),
            Square(),
            # Layer 3: Output layer, takes 64 features, outputs 2 (benign/malignant)
            nn.Linear(64, 2)
        )

    def forward(self, x):
        return self.net(x)