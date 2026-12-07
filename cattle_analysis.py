import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# 1. Load Raw Dataset
df = pd.read_csv('cattle_shipping_raw.csv')
print(f"Initial raw shape: {df.shape}")

# 2. Data Cleaning & Standardization
df = df.drop_duplicates(subset=['Shipment_ID']).copy()

# Clean Cattle_Breed casing, whitespace, and abbreviations
df['Cattle_Breed'] = df['Cattle_Breed'].astype(str).str.strip().str.title()
df['Cattle_Breed'] = df['Cattle_Breed'].replace({'Blk Angus': 'Black Angus'})

# Parse mixed date formats
df['Ship_Date'] = pd.to_datetime(df['Ship_Date'], format='mixed')

# Clean currency formatting ($ and commas)
for col in ['Freight_Cost', 'Fuel_Surcharge']:
    df[col] = (
        df[col].astype(str)
        .str.replace('$', '', regex=False)
        .str.replace(',', '', regex=False)
        .astype(float)
    )

# Handle missing values and remove impossible outliers
df['Feed_Water_Bedding_Cost'] = df['Feed_Water_Bedding_Cost'].fillna(df['Feed_Water_Bedding_Cost'].median())
df = df.dropna(subset=['Arrival_Weight_Lbs', 'Distance_Miles']).copy()
df = df[(df['Distance_Miles'] > 0) & (df['Arrival_Weight_Lbs'] <= df['Load_Weight_Lbs'])].copy()

# 3. Feature Engineering
df['Weight_Lost_Lbs'] = df['Load_Weight_Lbs'] - df['Arrival_Weight_Lbs']
df['Shrinkage_Pct'] = (df['Weight_Lost_Lbs'] / df['Load_Weight_Lbs']) * 100
df['Shrinkage_Loss_Dollars'] = df['Weight_Lost_Lbs'] * df['Market_Price_Per_Lb']
df['Direct_Shipping_Cost'] = df['Freight_Cost'] + df['Fuel_Surcharge'] + df['Feed_Water_Bedding_Cost']
df['Total_All_In_Cost'] = df['Direct_Shipping_Cost'] + df['Shrinkage_Loss_Dollars']
df['Direct_Cost_Per_Mile'] = df['Direct_Shipping_Cost'] / df['Distance_Miles']
df['All_In_Cost_Per_Mile'] = df['Total_All_In_Cost'] / df['Distance_Miles']

def get_season(month):
    if month in [12, 1, 2]:
        return 'Winter'
    elif month in [3, 4, 5]:
        return 'Spring'
    elif month in [6, 7, 8]:
        return 'Summer'
    else:
        return 'Fall'

df['Season'] = df['Ship_Date'].dt.month.apply(get_season)
print(f"Cleaned dataset shape: {df.shape}")
df.to_csv('cattle_shipping_clean.csv', index=False)

# 4. Business Question 1: Breed Survival Rate
q1 = df.groupby('Cattle_Breed').agg(
    Shipments=('Shipment_ID', 'count'),
    Total_Shipped=('Head_Shipped', 'sum'),
    Total_Survived=('Head_Survived', 'sum')
).reset_index()
q1['Survival_Rate_Pct'] = (q1['Total_Survived'] / q1['Total_Shipped']) * 100
q1 = q1.sort_values('Survival_Rate_Pct', ascending=False)
print("\nQuestion 1 - Breed Survival Rate:")
print(q1[['Cattle_Breed', 'Shipments', 'Total_Shipped', 'Total_Survived', 'Survival_Rate_Pct']])

# 5. Business Question 2: Cost per Mile Including Weight Lost
direct_cpm = df['Direct_Cost_Per_Mile'].mean()
shrink_cpm = (df['Shrinkage_Loss_Dollars'] / df['Distance_Miles']).mean()
total_cpm = df['All_In_Cost_Per_Mile'].mean()
print(f"\nQuestion 2 - Cost per Mile:")
print(f"Direct Shipping Cost/Mile: ${direct_cpm:.2f}")
print(f"Weight Loss (Shrinkage)/Mile: ${shrink_cpm:.2f}")
print(f"True All-In Cost/Mile: ${total_cpm:.2f}")

# 6. Business Question 3: Seasonal Operational Cost
season_order = ['Spring', 'Fall', 'Winter', 'Summer']
q3 = df.groupby('Season').agg(
    Shipments=('Shipment_ID', 'count'),
    Avg_Direct_Cost=('Direct_Shipping_Cost', 'mean'),
    Avg_Shrinkage_Loss=('Shrinkage_Loss_Dollars', 'mean'),
    Avg_Total_All_In_Cost=('Total_All_In_Cost', 'mean'),
    Avg_All_In_Cost_Per_Mile=('All_In_Cost_Per_Mile', 'mean')
).reindex(season_order).reset_index()
print("\nQuestion 3 - Seasonal Operational Cost:")
print(q3)

# 7. Visualizations
sns.set_theme(style="whitegrid")

# Chart 1: Breed Survival
plt.figure(figsize=(9, 5))
colors1 = ['#1b5e20' if i == 0 else '#4a7c59' for i in range(len(q1))]
ax1 = sns.barplot(data=q1, x='Cattle_Breed', y='Survival_Rate_Pct', palette=colors1)
plt.ylim(95.5, 100.0)
plt.title('Cattle Shipping Survival Rate by Breed', fontsize=14, fontweight='bold')
plt.xlabel('Cattle Breed', fontweight='bold')
plt.ylabel('Survival Rate (%)', fontweight='bold')
for p in ax1.patches:
    ax1.annotate(f"{p.get_height():.2f}%", (p.get_x() + p.get_width() / 2., p.get_height()),
                 ha='center', va='bottom', fontsize=10, fontweight='bold', xytext=(0, 4), textcoords='offset points')
plt.tight_layout()
plt.savefig('chart1_breed_survival.png', dpi=300)
plt.close()

# Chart 2: Cost per Mile Breakdown
plt.figure(figsize=(8, 5))
cats = ['Direct Transport\n(Freight + Fuel + Feed)', 'Transit Weight Loss\n(Shrinkage Value)', 'True All-In\nCost per Mile']
vals = [direct_cpm, shrink_cpm, total_cpm]
bars = plt.bar(cats, vals, color=['#2b5c8f', '#d95f02', '#1b4332'], width=0.55)
plt.ylim(0, total_cpm * 1.2)
plt.title('True Cost per Mile: Direct Transport vs. Cattle Weight Loss', fontsize=13, fontweight='bold')
plt.ylabel('Average Cost per Mile ($ USD)', fontweight='bold')
for bar in bars:
    yval = bar.get_height()
    plt.text(bar.get_x() + bar.get_width()/2.0, yval + 0.18, f"${yval:.2f}/mi", ha='center', va='bottom', fontsize=11, fontweight='bold')
plt.tight_layout()
plt.savefig('chart2_cost_per_mile.png', dpi=300)
plt.close()

# Chart 3: Seasonal Operational Cost
plt.figure(figsize=(9, 5.2))
x = np.arange(len(q3))
plt.bar(x, q3['Avg_Direct_Cost'], 0.55, label='Direct Shipping Cost (Freight, Fuel, Feed)', color='#2b5c8f')
plt.bar(x, q3['Avg_Shrinkage_Loss'], 0.55, bottom=q3['Avg_Direct_Cost'], label='Weight Loss (Shrinkage) Cost', color='#e07a5f')
plt.xticks(x, q3['Season'], fontsize=11, fontweight='bold')
plt.ylim(0, q3['Avg_Total_All_In_Cost'].max() * 1.18)
plt.title('Average Operational Cost per Shipment by Season', fontsize=14, fontweight='bold')
plt.ylabel('Average Cost per Shipment ($ USD)', fontweight='bold')
plt.legend(loc='upper left', frameon=True)
for i, total in enumerate(q3['Avg_Total_All_In_Cost']):
    plt.text(i, total + 110, f"${total:,.0f}", ha='center', va='bottom', fontsize=10.5, fontweight='bold')
plt.tight_layout()
plt.savefig('chart3_seasonal_cost.png', dpi=300)
plt.close()
