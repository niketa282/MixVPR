import json

with open('logs/sensitivity_test.json') as f:
    results = json.load(f)
print(results['baseline_r1'])
print(results['ratios'])
print(list(results['layers'].keys()))