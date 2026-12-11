# -*- coding: utf-8 -*-
"""
Created on Sat Oct 12 11:51:02 2024
implementation modified from: https://github.com/aladdinpersson/Machine-Learning-Collection/blob/master/ML/Pytorch/Basics/pytorch_rnn_gru_lstm.py
@author: Fan and TEO
"""
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

class LSTM(nn.Module):
    def __init__(self, 
        input_size, 
        hidden_size=128, 
        num_layers=1, 
        num_classes=1, 
        pred_len=1, 
        num_fc_layers=2):
        
        super(LSTM, self).__init__()
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.pred_len = pred_len
        self.num_classes = num_classes
        
        self.lstm = nn.LSTM(input_size, hidden_size, num_layers, batch_first=True)
        
        # original FC head
        self.fc = nn.Linear(hidden_size, pred_len * num_classes)

        # # Build a flexible FC head
        # fc_layers = []
        # in_dim = hidden_size
        # for i in range(num_fc_layers - 1):
        #     fc_layers.append(nn.Linear(in_dim, hidden_size))
        #     fc_layers.append(nn.ReLU())
        #     in_dim = hidden_size
        # fc_layers.append(nn.Linear(in_dim, pred_len * num_classes))

        # self.fc = nn.Sequential(*fc_layers)

    def forward(self, x_enc, x_mark_enc, x_dec, x_mark_dec):
        x = x_enc
        h0 = torch.zeros(self.num_layers, x.size(0), self.hidden_size).to(x.device)
        c0 = torch.zeros(self.num_layers, x.size(0), self.hidden_size).to(x.device)
    
        out, _ = self.lstm(x, (h0, c0))
        out = out[:, -1, :]
        out = self.fc(out)
        out = out.view(-1, self.pred_len, self.num_classes)
        
        return out

    def fit(self, X_train, y_train, num_epochs=50, learning_rate=0.001, batch_size=32):
        self.train()
        criterion = nn.MSELoss()
        optimizer = optim.Adam(self.parameters(), lr=learning_rate)
        
        dataset = TensorDataset(X_train, y_train)
        train_loader = DataLoader(dataset, batch_size=batch_size, shuffle=True)

        for epoch in range(num_epochs):
            epoch_loss = 0.0
            for X_batch, y_batch in train_loader:
                X_batch = X_batch.to(device)
                y_batch = y_batch.to(device)

                optimizer.zero_grad()
                outputs = self(X_batch)
                loss = criterion(outputs, y_batch)
                loss.backward()
                optimizer.step()

                epoch_loss += loss.item()

            if (epoch+1) % 10 == 0:
                print(f'Epoch [{epoch+1}/{num_epochs}], Loss: {epoch_loss / len(train_loader):.4f}')

    def predict(self, X, batch_size=64):
        self.eval()
        X = X.to(device)
        predictions = []
        with torch.no_grad():
            for i in range(0, len(X), batch_size):
                batch_predictions = self(X[i:i+batch_size])
                predictions.append(batch_predictions)
        return torch.cat(predictions).cpu()