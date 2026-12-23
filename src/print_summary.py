import pandas as pd

for path, label in [
    ('research_results/clean_data/master_benchmark_summary.csv', 'CLEAN (NON-INTERPOLATED) DATASET'),
    ('research_results/interpolated/master_benchmark_summary.csv', 'INTERPOLATED DATASET')
]:
    df = pd.read_csv(path)
    print("=" * 70)
    print(label)
    print("=" * 70)
    for _, r in df.iterrows():
        print(f"Model: {r['model']:<32} | Category: {r['category']}")
        print(f"  4-Class   : Val Acc = {r['val_acc_4class_mean']:5.2f}% +/- {r['val_acc_4class_std']:4.2f}% | Test Acc = {r['test_acc_4class_mean']:5.2f}% +/- {r['test_acc_4class_std']:4.2f}% | Test F1 = {r['test_f1_4class_mean']:.4f}")
        print(f"  3-Class   : Val Acc = {r['val_acc_3class_padi_jagung_others_mean']:5.2f}% +/- {r['val_acc_3class_padi_jagung_others_std']:4.2f}% | Test Acc = {r['test_acc_3class_padi_jagung_others_mean']:5.2f}% +/- {r['test_acc_3class_padi_jagung_others_std']:4.2f}% | Test F1 = {r['test_f1_3class_padi_jagung_others_mean']:.4f}")
        print(f"  2-Class   : Val Acc = {r['val_acc_2class_padi_others_mean']:5.2f}% +/- {r['val_acc_2class_padi_others_std']:4.2f}% | Test Acc = {r['test_acc_2class_padi_others_mean']:5.2f}% +/- {r['test_acc_2class_padi_others_std']:4.2f}% | Test F1 = {r['test_f1_2class_padi_others_mean']:.4f}")
        print(f"  Non-Padi  : Val Acc = {r['val_acc_non_padi_3class_mean']:5.2f}% +/- {r['val_acc_non_padi_3class_std']:4.2f}% | Test Acc = {r['test_acc_non_padi_3class_mean']:5.2f}% +/- {r['test_acc_non_padi_3class_std']:4.2f}% | Test F1 = {r['test_f1_non_padi_3class_mean']:.4f}")
        print("-" * 70)

