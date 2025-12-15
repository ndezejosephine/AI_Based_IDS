import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

print("\n=== 1. Load datasets ===")
# Load the training and testing CSV files
train_df = pd.read_csv("KDDTrain.csv")
test_df = pd.read_csv("KDDTest.csv")

# Display the shape of both datasets
print("Training shape:", train_df.shape)
print("Testing shape:", test_df.shape)

# Descriptive statistics for the training set
summary_stats = train_df.describe() 
print(summary_stats)
# Save statistics to a CSV file
summary_stats.to_csv("summary_stats_train.csv")

print("\n=== 3. Normal vs Attack Distribution ===")
# Count normal vs attack records in the training set
is_normal = train_df['attack_type'] == "normal"
normal_count = is_normal.sum()
attack_count = len(train_df) - normal_count

normal_percent = normal_count / len(train_df) * 100
attack_percent = attack_count / len(train_df) * 100

print(f"Normal: {normal_count} records ({normal_percent:.2f}%)")
print(f"Attack: {attack_count} records ({attack_percent:.2f}%)")

print("\n=== 4. Bar chart - Normal vs Attack (train & test) ===")

# Utility function to count normal/attack in a dataframe
def get_normal_attack_counts(df):
    is_normal = df['attack_type'] == "normal"
    normal = is_normal.sum()
    attack = len(df) - normal
    return normal, attack

# Compute counts for train and test sets
train_normal, train_attack = get_normal_attack_counts(train_df)
test_normal, test_attack = get_normal_attack_counts(test_df)

labels = ["Normal", "Attack"]
train_values = [train_normal, train_attack]
test_values = [test_normal, test_attack]

# Function to add value labels on top of bars
def add_value_labels(ax, values):
    for i, value in enumerate(values):
        ax.text(i, value + (max(values) * 0.01), f'{value:,}',
                ha='center', va='bottom', fontsize=11, fontweight='bold')

# Create figure with two side-by-side subplots
fig, axes = plt.subplots(1, 2, figsize=(10, 4))

# Plot for training set
axes[0].bar(labels, train_values, color=["#4CAF50", "#F44336"], width=0.6)
add_value_labels(axes[0], train_values)        
axes[0].set_title("Training Set: Normal vs Attack", fontsize=12, fontweight='bold')
axes[0].set_ylabel("Count", fontsize=10)
axes[0].tick_params(axis='x', labelsize=10)
axes[0].tick_params(axis='y', labelsize=10)
axes[0].set_facecolor("#f7f7f7")
axes[0].grid(axis='y', alpha=0.3, linestyle='--', linewidth=0.7)
axes[0].spines['top'].set_visible(False)
axes[0].spines['right'].set_visible(False)

# Plot for testing set
axes[1].bar(labels, test_values, color=["#4CAF50", "#F44336"], width=0.6)
add_value_labels(axes[1], test_values)        
axes[1].set_title("Testing Set: Normal vs Attack", fontsize=12, fontweight='bold')
axes[1].tick_params(axis='x', labelsize=10)
axes[1].tick_params(axis='y', labelsize=10)
axes[1].set_facecolor("#f7f7f7")
axes[1].grid(axis='y', alpha=0.3, linestyle='--', linewidth=0.7)
axes[1].spines['top'].set_visible(False)
axes[1].spines['right'].set_visible(False)

# Adjust spacing between subplots
fig.subplots_adjust(wspace=0.3)

plt.tight_layout()
# Save and display the figure
plt.savefig("normal_vs_attack_train_test.png")
plt.show()

print("\n=== 5. Correlation Heatmap ===")

# Correlation heatmap for numeric features
plt.figure(figsize=(12, 10))
corr = train_df.corr(numeric_only=True) 
sns.heatmap(corr, cmap="coolwarm")
plt.title("Correlation Heatmap - Training Dataset")
plt.tight_layout()
plt.savefig("correlation_heatmap_train.png")
plt.show()

print("\n=== 6. Attack Type Distribution ===")
# Function to add percentage labels on bars
def add_percentage_labels(ax):
    for p in ax.patches:                              
        height = p.get_height()
        ax.text(p.get_x() + p.get_width()/2.,     
                height + 0.5,                     
                f'{height:.1f}%',                 
                ha='center', va='bottom', 
                fontsize=10, fontweight='bold')

# Compute percentage of each attack type
attack_counts = train_df['attack_type'].value_counts()
attack_percent = attack_counts / len(train_df) * 100

print(attack_percent)

plt.figure(figsize=(10, 5))
attack_percent.plot(kind='bar')
plt.title("Attack Type Distribution (Training Set)")
plt.ylabel("Percentage of records")
plt.xlabel("Attack type")
add_percentage_labels(plt.gca())
plt.tight_layout()
plt.savefig("attack_type_distribution_train.png")
plt.show()