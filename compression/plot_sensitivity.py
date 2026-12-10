import json
import matplotlib.pyplot as plt

with open('logs/sensitivity_test.json') as f:
    results = json.load(f)
print(results['baseline_r1'])
print(results['ratios'])
print(list(results['layers'].keys()))

ratios = results['ratios']
layer_names = list(results['layers'].keys())
baseline = results['baseline_r1']

drops = []
for name in layer_names:
    row = []
    for r in ratios:
        r1 = results['layers'][name][str(r)]
        row.append(baseline - r1)
    drops.append(row)
print(drops)

fig, ax = plt.subplots()
im = ax.imshow(drops, cmap='Reds', aspect='auto')
fig.colorbar(im, ax=ax, label='R@1 drop (percentage points)')

ax.set_xticks(range(len(ratios)))

ratio_labels = []
for r in ratios:
    ratio_labels.append(f'{r:.0%}')

ax.set_xticklabels(ratio_labels)

ax.set_yticks(range(len(layer_names)))
ax.set_yticklabels(layer_names)
ax.set_xlabel('Fraction of layer weights pruned'),
ax.set_ylabel('Conv layer'), 
ax.set_title('Fine-grained sensitivity scan of ResNet50')
fig.savefig('logs/sensitivity_test.png', bbox_inches='tight', dpi=150)