import torch.nn as nn
import torch
class first_model(nn.Module):
    def __init__(self,ip_channel,is_quantized=False):
        super().__init__()
        self.is_quantized = is_quantized
        if self.is_quantized:
            self.quant = torch.ao.quantization.QuantStub()
            self.dequant = torch.ao.quantization.DeQuantStub()
        self.conv_layer = nn.Sequential(
            nn.Conv2d(in_channels=ip_channel,out_channels=16,kernel_size=3,padding=1),
            nn.BatchNorm2d(16),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2,stride=2),
            nn.Conv2d(in_channels=16,out_channels=32,kernel_size=3,padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2,stride=2),
            nn.Conv2d(in_channels=32,out_channels=64,kernel_size=3,padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.AvgPool2d(kernel_size=2,stride=2)
        )
        zeros = torch.zeros(1,ip_channel,32,32)
        op = self.conv_layer(zeros)
        self.flatten_size = op.shape[1]*op.shape[2]*op.shape[3]
        self.FCLayer = nn.Sequential(
           nn.Flatten(),
           nn.Linear(self.flatten_size,32),
           nn.ReLU(),
           nn.Dropout(0.3),
           nn.Linear(32,6),
        )
    def forward(self,X):
        if self.is_quantized:
            X = self.quant(X)
        op = self.conv_layer(X)
        op = self.FCLayer(op)
        if self.is_quantized:
            op = self.dequant(op)
        return op


