import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision
import torchvision.transforms as transforms
import numpy as np
import matplotlib.pyplot as plt
from torch.utils.data import DataLoader

# ==========================================
# 1. MODEL ARCHITECTURE DEFINITIONS
# ==========================================

# --- Architecture 1: ResNet18 (Supervised Baseline) ---
class ResidualBlock(nn.Module):
    def __init__(self, in_len, out_len, stride=1):
        super(ResidualBlock, self).__init__()
        
        self.conv1 = nn.Conv2d(in_len, out_len, kernel_size=3, stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_len)
        self.conv2 = nn.Conv2d(out_len, out_len, kernel_size=3, stride=1, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_len)
        
        layers = []
        if stride != 1 or in_len != out_len:
            layers.append(nn.Conv2d(in_len, out_len, kernel_size=1, stride=stride, bias=False))
            layers.append(nn.BatchNorm2d(out_len))
            self.shortcut = nn.Sequential(*layers)

        else:
            self.shortcut = nn.Sequential()
        

    def forward(self, x):
        out = self.conv1(x)
        out = self.bn1(out)
        out = F.relu(out)
        out = self.bn2(out)
        out = self.conv2(out)
        out += self.shortcut(x)
        out = F.relu(out)
        return out
    
    
class ResNet18(nn.Module):
    def __init__(self):
        super(ResNet18, self).__init__()
        
        self.conv1 = nn.Conv2d(3, 64, kernel_size=3, stride=1, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(64)
                
        self.layer1 = nn.Sequential(
            ResidualBlock(64, 64, stride=1),
            ResidualBlock(64, 64, stride=1)
        )
        self.layer2 = nn.Sequential(
            ResidualBlock(64, 128, stride=2),
            ResidualBlock(128, 128, stride=1)
        )
        self.layer3 = nn.Sequential(
            ResidualBlock(128, 256, stride=2),
            ResidualBlock(256, 256, stride=1)
        )
        
        self.layer4 = nn.Sequential(
            ResidualBlock(256, 512, stride=2),
            ResidualBlock(512, 512, stride=1)
        )
        
        self.linear = nn.Linear(512, 10)

    def create_block(self, out_len, stride):
        layers = []
        layers.append(ResidualBlock(self.in_len, out_len, stride=stride))
        self.in_len = out_len
        layers.append(ResidualBlock(self.in_len, out_len, stride=1))
        return nn.Sequential(*layers)
    
    def get_feature_space(self, x):
        out = self.conv1(x)
        out = self.bn1(out)
        out = F.relu(out)
        out = self.layer1(out)
        out = self.layer2(out)
        out = self.layer3(out)
        out = self.layer4(out)
        out = F.avg_pool2d(out, 4)
        out = out.view(out.size(0), -1)
        return out
    
    def forward(self, x):
        out = self.get_feature_space(x)
        out = self.linear(out)
        return out


# --- Architecture 2: WideResNet (Semi-Supervised Model) ---

class BasicBlock(nn.Module):
    def __init__(self, in_planes, out_planes, stride=1, dropout_rate=0.0):
        super().__init__()

        self.equal_in_out = (in_planes == out_planes)

        self.bn1 = nn.BatchNorm2d(in_planes)
        self.relu1 = nn.ReLU(inplace=True)

        self.conv1 = nn.Conv2d(
            in_planes, out_planes, kernel_size=3,
            stride=stride, padding=1, bias=False
        )

        self.bn2 = nn.BatchNorm2d(out_planes)
        self.relu2 = nn.ReLU(inplace=True)

        self.conv2 = nn.Conv2d(
            out_planes, out_planes, kernel_size=3,
            stride=1, padding=1, bias=False
        )

        self.dropout_rate = dropout_rate

        if not self.equal_in_out:
            self.shortcut = nn.Conv2d(
                in_planes, out_planes,
                kernel_size=1, stride=stride, bias=False
            )
        else:
            self.shortcut = nn.Identity()

    def forward(self, x):
        out = self.relu1(self.bn1(x))
        shortcut = x if self.equal_in_out else self.shortcut(out)

        out = self.conv1(out)
        out = self.relu2(self.bn2(out))

        if self.dropout_rate > 0:
            out = F.dropout(out, p=self.dropout_rate, training=self.training)

        out = self.conv2(out)

        return out + shortcut


class NetworkBlock(nn.Module):
    def __init__(self, num_layers, in_planes, out_planes,
                 block, stride, dropout_rate):
        super().__init__()

        layers = []
        for i in range(num_layers):
            layers.append(
                block(
                    in_planes if i == 0 else out_planes,
                    out_planes,
                    stride if i == 0 else 1,
                    dropout_rate
                )
            )

        self.layer = nn.Sequential(*layers)

    def forward(self, x):
        return self.layer(x)


class WideResNet(nn.Module):
    def __init__(self,
                 depth=28,
                 widen_factor=2,
                 num_classes=10,
                 dropout_rate=0.0):
        super().__init__()

        assert (depth - 4) % 6 == 0
        n = (depth - 4) // 6

        k = widen_factor
        channels = [16, 16*k, 32*k, 64*k]

        self.conv1 = nn.Conv2d(
            3, channels[0],
            kernel_size=3, stride=1,
            padding=1, bias=False
        )

        self.block1 = NetworkBlock(
            n, channels[0], channels[1],
            BasicBlock, 1, dropout_rate
        )

        self.block2 = NetworkBlock(
            n, channels[1], channels[2],
            BasicBlock, 2, dropout_rate
        )

        self.block3 = NetworkBlock(
            n, channels[2], channels[3],
            BasicBlock, 2, dropout_rate
        )

        self.bn = nn.BatchNorm2d(channels[3])
        self.relu = nn.ReLU(inplace=True)

        self.fc = nn.Linear(channels[3], num_classes)

        self._initialize_weights()

    def _initialize_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(
                    m.weight,
                    mode="fan_out",
                    nonlinearity="relu"
                )
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Linear):
                nn.init.zeros_(m.bias)

    def forward(self, x):
        x = self.conv1(x)

        x = self.block1(x)
        x = self.block2(x)
        x = self.block3(x)

        x = self.relu(self.bn(x))

        x = F.adaptive_avg_pool2d(x, 1)
        x = torch.flatten(x, 1)

        x = self.fc(x)
        return x


# ==========================================
# 2. FILE CONFIGURATION AND HARDWARE SETUP
# ==========================================
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# TODO: Adjust filenames here if your group used different names for the saved weights
sl_files = {
    '1%': './results/SL_1_percent_of_data.pt',
    '5%': './results/SL_5_percent_of_data.pt',
    '10%': './results/SL_10_percent_of_data.pt'
}

ssl_files = {
    '1%': './results/SSL_1_percent_of_data_02.pt',
    '5%': './results/SSL_5_percent_of_data.pt',
    '10%': './results/SSL_10_percent_of_data_02.pt'
}

budgets = ['1%', '5%', '10%']

# ==========================================
# 3. DATASET SEPARATION PROTOCOL
# ==========================================
transform_test = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010)),
])

full_testset = torchvision.datasets.CIFAR10(root='./data', train=False, download=True, transform=transform_test)

# Isolate specific test splits via reproducible manual seeds used during model creation
_, sl_test_set = torch.utils.data.random_split(full_testset, [5000, 5000], generator=torch.Generator().manual_seed(42))
_, ssl_test_set = torch.utils.data.random_split(full_testset, [5000, 5000], generator=torch.Generator().manual_seed(72))

sl_loader = DataLoader(sl_test_set, batch_size=128, shuffle=False)
ssl_loader = DataLoader(ssl_test_set, batch_size=128, shuffle=False)

# ==========================================
# 4. EVALUATION MODULE
# ==========================================
def calculate_top1_accuracy(model, loader):
    model.eval()
    correct = 0
    total = 0
    with torch.no_grad():
        for inputs, targets in loader:
            inputs, targets = inputs.to(device), targets.to(device)
            outputs = model(inputs)
            _, predicted = outputs.max(dim=1)
            total += targets.size(0)
            correct += predicted.eq(targets).sum().item()
    return (correct / total) * 100

# Containers for results
sl_accuracies = []
ssl_accuracies = []

print("Starting model performance extraction...")

for b in budgets:
    # --- Process Supervised Model ---
    sl_model = ResNet18().to(device)
    try:
        sl_model.load_state_dict(torch.load(sl_files[b], map_location=device))
        sl_acc = calculate_top1_accuracy(sl_model, sl_loader)
    except FileNotFoundError:
        print(f"Warning: {sl_files[b]} not found. Defaulting to 0.0%")
        sl_acc = 0.0
    sl_accuracies.append(sl_acc)
    
    # --- Process Semi-Supervised Model ---
    ssl_model = WideResNet(depth=28, widen_factor=2, num_classes=10).to(device)
    try:
        ssl_model.load_state_dict(torch.load(ssl_files[b], map_location=device))
        ssl_acc = calculate_top1_accuracy(ssl_model, ssl_loader)
    except FileNotFoundError:
        print(f"Warning: {ssl_files[b]} not found. Defaulting to 0.0%")
        ssl_acc = 0.0
    ssl_accuracies.append(ssl_acc)
    
    print(f"Budget {b:X>3} | Supervised Acc: {sl_acc:.2f}% | Semi-Supervised Acc: {ssl_acc:.2f}%")

# ==========================================
# 5. DATA VISUALIZATION (GROUPED BAR PLOT)
# ==========================================
x_locations = np.arange(len(budgets))
bar_width = 0.35

fig, ax = plt.subplots(figsize=(8, 5))

# Generate side-by-side grouped bars
rects_sl = ax.bar(x_locations - bar_width/2, sl_accuracies, bar_width, 
                  label='ResNet18 (Supervised Baseline)', color='#1f4e79', edgecolor='black', alpha=0.9)
rects_ssl = ax.bar(x_locations + bar_width/2, ssl_accuracies, bar_width, 
                   label='ResNet18 (Semi-Supervised / SSL)', color='#2e7d32', edgecolor='black', alpha=0.9)

# Polish axes labels and layout styling
ax.set_ylabel('Top-1 Accuracy (%)', fontsize=11, fontweight='bold')
ax.set_xlabel('Label Budget Split', fontsize=11, fontweight='bold')
ax.set_title('Top-1 Accuracy Comparison across Label Budgets', fontsize=13, fontweight='bold', pad=15)
ax.set_xticks(x_locations)
ax.set_xticklabels(budgets, fontsize=10)
ax.set_ylim(0, 105)
ax.legend(loc='upper left', frameon=True, facecolor='white', edgecolor='gray')
ax.grid(True, axis='y', linestyle='--', alpha=0.5)

# Attach value labels on top of each bar structure for report clarity
def add_value_labels(rects):
    for rect in rects:
        height = rect.get_height()
        if height > 0:
            ax.annotate(f'{height:.2f}%',
                        xy=(rect.get_x() + rect.get_width() / 2, height),
                        xytext=(0, 4),  # 4 points vertical text buffer offset
                        textcoords="offset points",
                        ha='center', va='bottom', fontsize=9, fontweight='semibold')

add_value_labels(rects_sl)
add_value_labels(rects_ssl)

plt.tight_layout()
plt.savefig('accuracy_comparison_diagram.png', dpi=300)
print("Plot successfully saved as 'accuracy_comparison_diagram.png'!")