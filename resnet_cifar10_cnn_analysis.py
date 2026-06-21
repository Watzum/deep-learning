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
        self.layer1 = nn.Sequential(ResidualBlock(64, 64, stride=1), ResidualBlock(64, 64, stride=1))
        self.layer2 = nn.Sequential(ResidualBlock(64, 128, stride=2), ResidualBlock(128, 128, stride=1))
        self.layer3 = nn.Sequential(ResidualBlock(128, 256, stride=2), ResidualBlock(256, 256, stride=1))
        self.layer4 = nn.Sequential(ResidualBlock(256, 512, stride=2), ResidualBlock(512, 512, stride=1))
        self.linear = nn.Linear(512, 10)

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
    '1%': 'SL_1_percent_of_data.pt',
    '5%': 'SL_5_percent_of_data.pt',
    '10%': 'SL_10_percent_of_data.pt'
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
    model = ResNet18().to(device)
    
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