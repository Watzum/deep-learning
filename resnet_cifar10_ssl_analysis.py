import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision
import torchvision.transforms as transforms
import numpy as np
import matplotlib.pyplot as plt
from torch.utils.data import DataLoader
from torch.optim import LBFGS

# ==========================================
# 1. MODEL ARCHITECTURE DEFINITION
# ==========================================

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
# 2. DATA PREPARATION AND SETUP
# ==========================================
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

transform_test = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010)),
])

# Splitting test dataset into validation (for temperature scaling) and test sets
full_testset = torchvision.datasets.CIFAR10(root='./data', train=False, download=True, transform=transform_test)
val_set, test_set = torch.utils.data.random_split(full_testset, [5000, 5000], generator=torch.Generator().manual_seed(42))

val_loader = DataLoader(val_set, batch_size=128, shuffle=False)
test_loader = DataLoader(test_set, batch_size=128, shuffle=False)

budgets = ['1%', '5%', '10%']
model_files = {
    '1%': './results/SSL_1_percent_of_data_02.pt',
    '5%': './results/SSL_5_percent_of_data.pt',
    '10%': './results/SSL_10_percent_of_data_02.pt'
}

# ==========================================
# 3. HELPER FUNCTIONS FOR EVALUATION
# ==========================================
def get_logits_and_targets(model, loader):
    model.eval()
    all_logits, all_targets = [], []
    with torch.no_grad():
        for inputs, targets in loader:
            inputs = inputs.to(device)
            logits = model(inputs)
            all_logits.append(logits.cpu())
            all_targets.append(targets)
    return torch.cat(all_logits, dim=0), torch.cat(all_targets, dim=0)

def compute_ece_and_plots_data(logits, targets, n_bins=10):
    probs = torch.softmax(logits, dim=1)
    confidences, predictions = torch.max(probs, dim=1)
    accuracies = predictions.eq(targets)
    
    ece = 0.0
    bin_boundaries = torch.linspace(0, 1, n_bins + 1)
    bin_accs, bin_confs, bin_sizes = [], [], []
    
    for i in range(n_bins):
        bin_lower, bin_upper = bin_boundaries[i], bin_boundaries[i + 1]
        in_bin = confidences.gt(bin_lower) & confidences.le(bin_upper)
        prop_in_bin = in_bin.float().mean().item()
        
        if prop_in_bin > 0:
            accuracy_in_bin = accuracies[in_bin].float().mean().item()
            avg_confidence_in_bin = confidences[in_bin].mean().item()
            ece += np.abs(avg_confidence_in_bin - accuracy_in_bin) * prop_in_bin
            
            bin_accs.append(accuracy_in_bin)
            bin_confs.append(avg_confidence_in_bin)
        else:
            bin_accs.append(0.0)
            bin_confs.append(0.0)
        bin_sizes.append(prop_in_bin)
        
    return ece, bin_accs, bin_confs

def fit_temperature(logits, targets):
    """ Optimizes the temperature parameter T on the validation set """
    temperature = nn.Parameter(torch.ones(1) * 1.5)
    criterion = nn.CrossEntropyLoss()
    optimizer = LBFGS([temperature], lr=0.01, max_iter=50)
    
    def eval_loss():
        optimizer.zero_grad()
        loss = criterion(logits / temperature, targets)
        loss.backward()
        return loss
    
    optimizer.step(eval_loss)
    return max(temperature.item(), 0.1)

# ==========================================
# 4. MAIN EVALUATION LOOP
# ==========================================
results = {}

for b in budgets:
    print(f"=== Processing Label Budget: {b} ===")
    model = WideResNet().to(device)
    
    # Load model weights
    state_dict = torch.load(model_files[b], map_location=device)
    model.load_state_dict(state_dict)
    
    # Extract logits
    val_logits, val_targets = get_logits_and_targets(model, val_loader)
    test_logits, test_targets = get_logits_and_targets(model, test_loader)
    
    # Evaluate baseline metrics before calibration
    probs_before = torch.softmax(test_logits, dim=1)
    acc_before = (probs_before.argmax(dim=1) == test_targets).float().mean().item() * 100
    ece_before, bin_accs_b, bin_confs_b = compute_ece_and_plots_data(test_logits, test_targets)
    
    # Perform Temperature Scaling calibration
    T_opt = fit_temperature(val_logits, val_targets)
    
    # Apply calibrated temperature to test logits
    test_logits_after = test_logits / T_opt
    ece_after, bin_accs_a, bin_confs_a = compute_ece_and_plots_data(test_logits_after, test_targets)
    
    results[b] = {
        'accuracy': acc_before,
        'ece_before': ece_before,
        'ece_after': ece_after,
        'T': T_opt,
        'bin_accs_b': bin_accs_b, 'bin_confs_b': bin_confs_b,
        'bin_accs_a': bin_accs_a, 'bin_confs_a': bin_confs_a
    }

# ==========================================
# 5. VISUALIZATION AND PLOTS
# ==========================================

# Plot 1: Performance vs. Label Budget (Accuracy)
plt.figure(figsize=(6, 4))
acc_values = [results[b]['accuracy'] for b in budgets]
plt.plot(budgets, acc_values, marker='o', color='darkblue', linewidth=2)
plt.title('Top-1 Accuracy vs. Label Budget')
plt.xlabel('Label Budget')
plt.ylabel('Accuracy (%)')
plt.grid(True, linestyle='--')
plt.savefig('accuracy_vs_budget.png', dpi=300)
plt.show()

# Plot 2: Reliability Diagrams (Before and After Calibration)
fig, axs = plt.subplots(3, 2, figsize=(12, 15))
bin_boundaries = np.linspace(0, 1, 11)
bin_centers = (bin_boundaries[:-1] + bin_boundaries[1:]) / 2

for idx, b in enumerate(budgets):
    # Before Calibration
    axs[idx, 0].bar(bin_centers, results[b]['bin_accs_b'], width=0.1, edgecolor='black', color='tomato', alpha=0.7, label='Outputs')
    axs[idx, 0].plot([0, 1], [0, 1], linestyle='--', color='gray', label='Perfect calibration')
    axs[idx, 0].set_title(f'Before Calibration ({b} Budget) | ECE: {results[b]["ece_before"]:.4f}')
    axs[idx, 0].set_xlabel('Confidence')
    axs[idx, 0].set_ylabel('Accuracy')
    axs[idx, 0].legend()
    axs[idx, 0].grid(True, alpha=0.3)
    
    # After Calibration
    axs[idx, 1].bar(bin_centers, results[b]['bin_accs_a'], width=0.1, edgecolor='black', color='lightgreen', alpha=0.7, label='Outputs')
    axs[idx, 1].plot([0, 1], [0, 1], linestyle='--', color='gray', label='Perfect calibration')
    axs[idx, 1].set_title(f'After Calibration ({b} Budget) | T={results[b]["T"]:.2f} | ECE: {results[b]["ece_after"]:.4f}')
    axs[idx, 1].set_xlabel('Confidence')
    axs[idx, 1].set_ylabel('Accuracy')
    axs[idx, 1].legend()
    axs[idx, 1].grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('reliability_diagrams.png', dpi=300)
plt.show()

# Print markdown-ready table for the final report
print("\n" + "="*70)
print(f"{'Budget':<10} | {'Top-1 Acc (%)':<15} | {'ECE Before':<12} | {'ECE After':<12} | {'Opt Temp (T)':<10}")
print("="*70)
for b in budgets:
    print(f"{b:<10} | {results[b]['accuracy']:<15.2f} | {results[b]['ece_before']:<12.4f} | {results[b]['ece_after']:<12.4f} | {results[b]['T']:<10.2f}")
print("="*70)