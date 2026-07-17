"""
Standalone script: boxplot of realized volatility by signal category.
Reads from the existing volatility_master_data.csv — no re-run needed.
"""

import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

CSV = 'outputs/volatility_master_data.csv'
OUT = 'outputs/boxplot_by_signal_category.png'

df = pd.read_csv(CSV)
df = df.dropna(subset=['realized_volatility', 'signal_category'])

# Order categories low → high intensity
order  = ['Low', 'Medium', 'High']
colors = {'Low': '#4c9be8', 'Medium': '#f5a623', 'High': '#e74c3c'}

groups = [df.loc[df['signal_category'] == cat, 'realized_volatility'].values
          for cat in order]

fig, ax = plt.subplots(figsize=(8, 6))

bp = ax.boxplot(
    groups,
    tick_labels=order,
    patch_artist=True,
    medianprops=dict(color='black', linewidth=2),
    whiskerprops=dict(linewidth=1.5),
    capprops=dict(linewidth=1.5),
    flierprops=dict(marker='o', markersize=4, linestyle='none', alpha=0.5),
)

for patch, cat in zip(bp['boxes'], order):
    patch.set_facecolor(colors[cat])
    patch.set_alpha(0.75)

for flier, cat in zip(bp['fliers'], order):
    flier.set_markerfacecolor(colors[cat])
    flier.set_markeredgecolor(colors[cat])

# Annotate with n and median
for i, (cat, grp) in enumerate(zip(order, groups), start=1):
    ax.text(i, ax.get_ylim()[0] - 1.5, f'n={len(grp)}',
            ha='center', va='top', fontsize=9, color='#555555')

ax.set_title('Realized Volatility by Social Media Signal Category', fontsize=13, fontweight='bold')
ax.set_xlabel('Signal Category', fontsize=11)
ax.set_ylabel('Realized Volatility (%)', fontsize=11)
ax.grid(axis='y', alpha=0.3)
ax.set_facecolor('#f9f9f9')
fig.patch.set_facecolor('white')

plt.tight_layout()
plt.savefig(OUT, dpi=150, bbox_inches='tight')
print(f"Saved: {OUT}")
plt.show()
