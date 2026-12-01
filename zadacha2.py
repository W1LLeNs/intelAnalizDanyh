from itertools import combinations
import pandas as pd

# вихідні транзакції з таблиці (перетворені на множини унікальних об'єктів)
raw_transactions = [
    [0, 1, 2, 5, 7, 9],
    [1, 2, 7, 8],
    [0, 5, 9, 8, 9],
    [1, 2, 4, 5, 7],
    [0, 1, 2, 5, 9],
    [0, 1, 2, 9],
    [0, 3, 4, 5, 8, 9],
    [3, 4, 1, 2, 7, 8],
    [5, 6, 7],
    [0, 5, 6, 8, 9]
]

transactions = [set(t) for t in raw_transactions]
N = len(transactions)
MIN_SUP = 3

def get_support_count(itemset, trans_list):
    return sum(1 for t in trans_list if itemset.issubset(t))

# алгоритм Apriori: пошук частих наборів
frequent_itemsets = {}  # словник {frozenset: support_count}

# крок 1: L1 (1-елементні набори)
all_items = sorted({item for t in transactions for item in t})
k = 1
current_L = {}

print(f"=== КРОК {k}: Кандидати C{k} та часті набори L{k} (min_sup = {MIN_SUP}) ===")
rows_c1 = []
for item in all_items:
    iset = frozenset([item])
    sup = get_support_count(iset, transactions)
    passed = sup >= MIN_SUP
    rows_c1.append({'Набір': f"{{{item}}}", 'Support (кількість)': sup, 'Support (%)': sup / N, 'Статус': 'L1' if passed else 'Відсіяно'})
    if passed:
        current_L[iset] = sup

print(pd.DataFrame(rows_c1).to_string(index=False))
frequent_itemsets.update(current_L)

# кроки k >= 2
while current_L:
    k += 1
    prev_sets = list(current_L.keys())
    # генерація кандидатів C_k шляхом об'єднання наборів з L_{k-1}
    candidates = set()
    for i in range(len(prev_sets)):
        for j in range(i + 1, len(prev_sets)):
            union_set = prev_sets[i] | prev_sets[j]
            if len(union_set) == k:
                # перевірка властивості антимонотонності Apriori (усі підмножини розміру k-1 мають бути в L_{k-1})
                if all(frozenset(sub) in current_L for sub in combinations(union_set, k - 1)):
                    candidates.add(union_set)
    
    if not candidates:
        break

    next_L = {}
    rows_ck = []
    for cand in sorted(candidates, key=lambda s: sorted(s)):
        sup = get_support_count(cand, transactions)
        passed = sup >= MIN_SUP
        label = "{" + ", ".join(map(str, sorted(cand))) + "}"
        rows_ck.append({
            'Набір': label,
            'Support (кількість)': sup,
            'Support (%)': round(sup / N, 2),
            'Статус': f'L{k}' if passed else 'Відсіяно'
        })
        if passed:
            next_L[cand] = sup

    print(f"\n=== КРОК {k}: Кандидати C{k} та часті набори L{k} ===")
    print(pd.DataFrame(rows_ck).to_string(index=False))
    
    frequent_itemsets.update(next_L)
    current_L = next_L

# генерація асоціативних правил із двома предметами в умові (|X| = 2)
print("\n=== АСОЦІАТИВНІ ПРАВИЛА З ДВОМА ПРЕДМЕТАМИ В УМОВІ (|X| = 2) ===")
rules_rows = []

for itemset, sup_xy_count in frequent_itemsets.items():
    if len(itemset) >= 3:  # Щоб в умові було 2 предмети, а в наслідку хоча б 1
        for ant_tuple in combinations(sorted(itemset), 2):
            antecedent = frozenset(ant_tuple)
            consequent = itemset - antecedent
            
            sup_x_count = frequent_itemsets[antecedent]
            sup_y_count = frequent_itemsets[consequent]
            
            sup_xy = sup_xy_count / N
            sup_x = sup_x_count / N
            sup_y = sup_y_count / N
            
            confidence = sup_xy_count / sup_x_count
            lift = confidence / sup_y
            
            ant_str = "{" + ", ".join(map(str, sorted(antecedent))) + "}"
            cons_str = "{" + ", ".join(map(str, sorted(consequent))) + "}"
            
            rules_rows.append({
                'Правило (X -> Y)': f"{ant_str} -> {cons_str}",
                'Sup(X∪Y)': f"{sup_xy_count}/{N} ({sup_xy:.2f})",
                'Sup(X)': f"{sup_x_count}/{N}",
                'Confidence': round(confidence, 3),
                'Lift': round(lift, 3)
            })

df_rules = pd.DataFrame(rules_rows)
print(df_rules.to_string(index=False))