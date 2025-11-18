import torch.nn as nn
import torch


class DenseLayer(nn.Module):
    def __init__(self, in_channels, growth_rate):
        super().__init__()
        inner_channels = 4 * growth_rate # bottle neck output
        self.bn1 = nn.BatchNorm2d(in_channels)
        self.relu1 = nn.ReLU(inplace=True)
        self.conv1 = nn.Conv2d(in_channels,inner_channels,kernel_size=1,stride=1,bias=False)
        self.bn2 = nn.BatchNorm2d(inner_channels)
        self.relu2 = nn.ReLU(inplace=True)
        self.conv2 = nn.Conv2d(inner_channels,growth_rate, kernel_size=3,stride=1,padding=1, bias=False)

    def forward(self,x):
        out = self.bn1(x)
        out = self.relu1(out)
        out = self.conv1(out)
        out = self.bn2(out)
        out = self.relu2(out)
        out = self.conv2(out)
        out = torch.cat([x,out],dim=1) # concatenation
        return out

class DenseBlock(nn.Module):
    def __init__(self, num_layers, in_channels, growth_rate):
        super().__init__()
        self.layers = nn.ModuleList()
        for i in range(num_layers):
            self.layers.append(DenseLayer((in_channels + i * growth_rate),growth_rate))

    def forward(self,x):
        for layer in self.layers:
            x = layer(x)
        return x

class TransitionLayer(nn.Module):
    def __init__(self,in_channels,compression_rate=0.5):
        super().__init__()
        out_channels = int(in_channels * compression_rate)
        self.bn = nn.BatchNorm2d(in_channels)
        self.relu = nn.ReLU(inplace=True)
        self.conv = nn.Conv2d(in_channels,out_channels,kernel_size=1,stride=1,bias=False)
        self.avg_pool = nn.AvgPool2d(kernel_size=2,stride=2)

    def forward(self,x):
        out = self.bn(x)
        out = self.relu(out)
        out = self.conv(out)
        out = self.avg_pool(out)
        return out

class DenseNet(nn.Module):
    def __init__(self,growth_rate=32,compression_rate=0.5,num_classes=100):
        super().__init__()
        self.conv1 = nn.Conv2d(3, 64, kernel_size=7, stride=2, padding=3, bias=False)
        self.bn1 = nn.BatchNorm2d(64)
        self.relu1 = nn.ReLU(inplace=True)
        self.max_pool = nn.MaxPool2d(kernel_size=3, stride=2, padding=1)

        # Dense Block 1
        num_channels = 64
        self.block1 = DenseBlock(6, num_channels, growth_rate)
        num_channels = num_channels + 6 * growth_rate  # 256
        self.transition1 = TransitionLayer(num_channels, compression_rate)
        num_channels = int(num_channels * compression_rate)  # 128

        # Dense Block 2
        self.block2 = DenseBlock(12, num_channels, growth_rate)
        num_channels = num_channels + 12 * growth_rate  # 128 + 384 = 512
        self.transition2 = TransitionLayer(num_channels, compression_rate)
        num_channels = int(num_channels * compression_rate)  # 256

        # Dense Block 3
        self.block3 = DenseBlock(24, num_channels, growth_rate)
        num_channels = num_channels + 24 * growth_rate  # 256 + 768 = 1024
        self.transition3 = TransitionLayer(num_channels, compression_rate)
        num_channels = int(num_channels * compression_rate)  # 512

        # Dense Block 4
        self.block4 = DenseBlock(16, num_channels, growth_rate)
        num_channels = num_channels + 16 * growth_rate  # 512 + 512 = 1024

        # Classifier
        self.bn_final = nn.BatchNorm2d(num_channels)
        self.relu_final = nn.ReLU(inplace=True)
        self.gap = nn.AdaptiveAvgPool2d((1, 1))
        self.fc = nn.Linear(num_channels, num_classes)

        # weight initialization
        self._initialize_weights()

    def _initialize_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.Linear):
                nn.init.constant_(m.bias, 0)

    def forward(self, x):
        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu1(out)
        out = self.max_pool(out)

        out = self.block1(out)
        out = self.transition1(out)
        out = self.block2(out)
        out = self.transition2(out)
        out = self.block3(out)
        out = self.transition3(out)
        out = self.block4(out)

        out = self.bn_final(out)
        out = self.relu_final(out)
        out = self.gap(out)
        out = torch.flatten(out, 1)
        out = self.fc(out)
        return out