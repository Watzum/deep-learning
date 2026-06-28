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
# 1. MODEL ARCHITECTURE DEFINITIONS
# ==========================================

# --- Architecture 1: Basic CNN (100% Budget) ---
import torch.nn as nn
import torch.nn.functional as F

class BasicCNN(nn.Module):
    def __init__(self):
        super(BasicCNN, self).__init__()
        self.conv1 = nn.Conv2d(3, 32, 3) 
        
        self.conv2 = nn.Conv2d(32, 64, 3)
        
        self.fc1 = nn.Linear(64 * 6 * 6, 128)  

        self.fc2 = nn.Linear(128, 10)

    def forward(self, x):
        # Input: [batch_size, 3, 32, 32]
        x = F.relu(self.conv1(x))
         # Output: [batch_size, 32, 30, 30]
        x = F.max_pool2d(x, 2)
        # Shape: [batch_size, 32, 15, 15]
        x = F.relu(self.conv2(x))
        # Shape: [batch_size, 64, 13, 13]
        x = F.max_pool2d(x, 2)
        # Shape: [batch_size, 64, 6, 6]
        
        x = x.view(-1, 64 * 6 * 6) # Flattening
        x = F.relu(self.fc1(x))
        x = self.fc2(x)
        return F.log_softmax(x, dim=1)


# --- Architecture 2: ResNet18 (100% Budget) ---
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


# ==========================================
# 2. CONFIGURATION AND DATASETS SETUP
# ==========================================
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# TODO: Adjust these filenames to match your exact file names for the 100% budget weights
model_configs = {
    'Basic CNN (100%)': {'class': BasicCNN, 'file': './results/basicCNN_100_percent_of_data.pt', 'color': '#d32f2f'},
    'ResNet (100%)': {'class': ResNet18, 'file': './results/SL_100_percent_of_data.pt', 'color': '#1f4e79'}
}

transform_test = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010)),
])

full_testset = torchvision.datasets.CIFAR10(root='./data', train=False, download=True, transform=transform_test)

# Clean, repeatable split utilizing manual seed 42
val_set, test_set = torch.utils.data.random_split(full_testset, [5000, 5000], generator=torch.Generator().manual_seed(42))

val_loader = DataLoader(val_set, batch_size=128, shuffle=False)
test_loader = DataLoader(test_set, batch_size=128, shuffle=False)


# ==========================================
# 3. EVALUATION AND CALIBRATION CORE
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
    bin_accs, bin_confs = [], []
    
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
# 4. RUN METRIC COMPUTATIONS
# ==========================================
results = {}

for name, cfg in model_configs.items():
    print(f"-> Evaluating & Calibrating {name}...")
    model = cfg['class']().to(device)
    
    try:
        model.load_state_dict(torch.load(cfg['file'], map_location=device))
    except FileNotFoundError:
        print(f"Warning: Could not find checkpoint file '{cfg['file']}'. Skipping configuration.\n")
        continue
    
    # 1. Fetch Logits
    val_logits, val_targets = get_logits_and_targets(model, val_loader)
    test_logits, test_targets = get_logits_and_targets(model, test_loader)
    
    # 2. Extract Top-1 Accuracy & Base ECE
    probs_before = torch.softmax(test_logits, dim=1)
    acc_before = (probs_before.argmax(dim=1) == test_targets).float().mean().item() * 100
    ece_before, bin_accs_b, bin_confs_b = compute_ece_and_plots_data(test_logits, test_targets)
    
    # 3. Optimize Post-Hoc Temperature Parameter
    T_opt = fit_temperature(val_logits, val_targets)
    
    # 4. Extract Calibrated ECE
    test_logits_after = test_logits / T_opt
    ece_after, bin_accs_a, bin_confs_a = compute_ece_and_plots_data(test_logits_after, test_targets)
    
    results[name] = {
        'accuracy': acc_before,
        'ece_before': ece_before,
        'ece_after': ece_after,
        'T': T_opt,
        'color': cfg['color'],
        'bin_accs_b': bin_accs_b, 'bin_confs_b': bin_confs_b,
        'bin_accs_a': bin_accs_a, 'bin_confs_a': bin_confs_a
    }


# ==========================================
# 5. GENERATE ALL OUTPUT PLOTS & REPORTS
# ==========================================
if results:
    models_list = list(results.keys())
    
    # ----------------------------------------------------
    # PLOT 1: Top-1 Accuracy Bars
    # ----------------------------------------------------
    accuracies = [results[name]['accuracy'] for name in models_list]
    bar_colors = [results[name]['color'] for name in models_list]

    fig_acc, ax_acc = plt.subplots(figsize=(6, 5))
    bars = ax_acc.bar(models_list, accuracies, color=bar_colors, edgecolor='black', width=0.4, alpha=0.9)

    ax_acc.set_ylabel('Top-1 Accuracy (%)', fontsize=11, fontweight='bold')
    ax_acc.set_title('100% Label Budget: Accuracy Comparison', fontsize=12, fontweight='bold', pad=15)
    ax_acc.set_ylim(0, 105)
    ax_acc.grid(True, axis='y', linestyle='--', alpha=0.5)

    for bar in bars:
        height = bar.get_height()
        if height > 0:
            ax_acc.annotate(f'{height:.2f}%',
                        xy=(bar.get_x() + bar.get_width() / 2, height),
                        xytext=(0, 4), 
                        textcoords="offset points",
                        ha='center', va='bottom', fontsize=10, fontweight='semibold')

    plt.tight_layout()
    plt.savefig('accuracy_100_percent_comparison.png', dpi=300)
    plt.show()
    print("\n[Saved Image] Accuracy chart -> 'accuracy_100_percent_comparison.png'")

    # ----------------------------------------------------
    # PLOT 2: Reliability Calibration Grid
    # ----------------------------------------------------
    fig_cal, axs_cal = plt.subplots(len(results), 2, figsize=(12, 5 * len(results)))
    bin_boundaries = np.linspace(0, 1, 11)
    bin_centers = (bin_boundaries[:-1] + bin_boundaries[1:]) / 2

    for idx, name in enumerate(models_list):
        # Left Column: Before Calibration
        axs_cal[idx, 0].bar(bin_centers, results[name]['bin_accs_b'], width=0.1, edgecolor='black', color='salmon', alpha=0.7, label='Outputs')
        axs_cal[idx, 0].plot([0, 1], [0, 1], linestyle='--', color='gray', label='Perfect calibration')
        axs_cal[idx, 0].set_title(f'{name} Before Calibration | ECE: {results[name]["ece_before"]:.4f}')
        axs_cal[idx, 0].set_xlabel('Confidence')
        axs_cal[idx, 0].set_ylabel('Accuracy')
        axs_cal[idx, 0].legend()
        axs_cal[idx, 0].grid(True, alpha=0.3)
        
        # Right Column: After Calibration
        axs_cal[idx, 1].bar(bin_centers, results[name]['bin_accs_a'], width=0.1, edgecolor='black', color='skyblue', alpha=0.7, label='Outputs')
        axs_cal[idx, 1].plot([0, 1], [0, 1], linestyle='--', color='gray', label='Perfect calibration')
        axs_cal[idx, 1].set_title(f'{name} After Calibration | T={results[name]["T"]:.2f} | ECE: {results[name]["ece_after"]:.4f}')
        axs_cal[idx, 1].set_xlabel('Confidence')
        axs_cal[idx, 1].set_ylabel('Accuracy')
        axs_cal[idx, 1].legend()
        axs_cal[idx, 1].grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig('accuracy_100_percent_calibration_diagrams.png', dpi=300)
    plt.show()
    print("[Saved Image] Calibration grids -> 'accuracy_100_percent_calibration_diagrams.png'\n")

    # ----------------------------------------------------
    # PRINT MARKDOWN REPORT TABLE
    # ----------------------------------------------------
    print("="*80)
    print(f"{'Model (100% Budget)':<22} | {'Top-1 Acc (%)':<15} | {'ECE Before':<12} | {'ECE After':<12} | {'Opt Temp (T)':<10}")
    print("="*80)
    for name in models_list:
        print(f"{name:<22} | {results[name]['accuracy']:<15.2f} | {results[name]['ece_before']:<12.4f} | {results[name]['ece_after']:<12.4f} | {results[name]['T']:<10.2f}")
    print("="*80)