"""Compute 60/20/20 time-ordered splits by loan count per segment×scenario.
Fed the monthly segment breakdown that we pulled from Redshift.
"""
from collections import defaultdict
import math

# (disb_month, seg, vt, mature_loans, fraud)
rows = [
('2023-08','ETC','CARGO',61,5),('2023-09','ETC','CARGO',110,25),('2023-10','ETC','CARGO',101,10),
('2023-11','ETC','CARGO',101,11),('2023-12','ETC','CARGO',113,8),('2024-01','ETC','CARGO',118,3),
('2024-02','ETC','CARGO',136,12),('2024-03','ETC','CARGO',127,6),('2024-04','ETC','CARGO',56,2),
('2024-05','ETC','CARGO',74,4),('2024-06','ETC','CARGO',73,3),('2024-07','ETC','CARGO',76,5),
('2024-08','ETC','CARGO',83,2),('2024-09','ETC','CARGO',58,1),('2024-10','ETC','CARGO',56,0),
('2024-11','ETC','CARGO',58,2),('2024-12','ETC','CARGO',41,3),('2025-01','ETC','CARGO',74,4),
('2025-02','ETC','CARGO',53,2),('2025-03','ETC','CARGO',83,5),('2025-04','ETC','CARGO',42,0),
('2025-05','ETC','CARGO',36,0),('2025-06','ETC','CARGO',52,3),('2025-07','ETC','CARGO',16,0),
('2025-08','ETC','CARGO',3,1),('2025-09','ETC','CARGO',1,0),('2025-10','ETC','CARGO',2,1),
('2024-01','ETC','PASSENGER',2,1),('2024-02','ETC','PASSENGER',20,1),('2024-03','ETC','PASSENGER',40,2),
('2024-04','ETC','PASSENGER',72,2),('2024-05','ETC','PASSENGER',110,9),('2024-06','ETC','PASSENGER',175,22),
('2024-07','ETC','PASSENGER',209,23),('2024-08','ETC','PASSENGER',214,15),('2024-09','ETC','PASSENGER',215,23),
('2024-10','ETC','PASSENGER',353,32),('2024-11','ETC','PASSENGER',343,40),('2024-12','ETC','PASSENGER',195,27),
('2025-01','ETC','PASSENGER',218,23),('2025-02','ETC','PASSENGER',197,21),('2025-03','ETC','PASSENGER',213,15),
('2025-04','ETC','PASSENGER',163,5),('2025-05','ETC','PASSENGER',218,13),('2025-06','ETC','PASSENGER',118,4),
('2025-07','ETC','PASSENGER',45,0),('2025-08','ETC','PASSENGER',28,0),('2025-09','ETC','PASSENGER',11,0),
('2025-10','ETC','PASSENGER',1,0),('2025-11','ETC','PASSENGER',1,0),
('2022-05','NTC','CARGO',29,1),('2022-06','NTC','CARGO',26,1),('2022-07','NTC','CARGO',50,0),
('2022-08','NTC','CARGO',35,1),('2022-09','NTC','CARGO',91,7),('2022-10','NTC','CARGO',102,3),
('2022-11','NTC','CARGO',98,3),('2022-12','NTC','CARGO',110,3),('2023-01','NTC','CARGO',117,4),
('2023-02','NTC','CARGO',188,4),('2023-03','NTC','CARGO',150,6),('2023-04','NTC','CARGO',119,5),
('2023-05','NTC','CARGO',90,3),('2023-06','NTC','CARGO',93,7),('2023-07','NTC','CARGO',99,12),
('2023-08','NTC','CARGO',55,11),('2023-09','NTC','CARGO',24,2),('2023-10','NTC','CARGO',42,12),
('2023-11','NTC','CARGO',29,4),('2023-12','NTC','CARGO',34,2),('2024-01','NTC','CARGO',43,5),
('2024-02','NTC','CARGO',48,3),('2024-03','NTC','CARGO',47,2),('2024-04','NTC','CARGO',15,0),
('2024-05','NTC','CARGO',19,1),('2024-06','NTC','CARGO',20,0),('2024-07','NTC','CARGO',15,1),
('2024-08','NTC','CARGO',21,0),('2024-09','NTC','CARGO',21,1),('2024-10','NTC','CARGO',41,0),
('2024-11','NTC','CARGO',29,0),('2024-12','NTC','CARGO',16,0),('2025-01','NTC','CARGO',21,2),
('2025-02','NTC','CARGO',13,0),('2025-03','NTC','CARGO',15,0),('2025-04','NTC','CARGO',13,0),
('2025-05','NTC','CARGO',6,1),('2025-06','NTC','CARGO',1,0),('2025-07','NTC','CARGO',4,0),
('2024-01','NTC','PASSENGER',2,0),('2024-02','NTC','PASSENGER',25,1),('2024-03','NTC','PASSENGER',27,1),
('2024-04','NTC','PASSENGER',47,2),('2024-05','NTC','PASSENGER',94,13),('2024-06','NTC','PASSENGER',131,17),
('2024-07','NTC','PASSENGER',150,13),('2024-08','NTC','PASSENGER',186,19),('2024-09','NTC','PASSENGER',217,32),
('2024-10','NTC','PASSENGER',339,30),('2024-11','NTC','PASSENGER',411,65),('2024-12','NTC','PASSENGER',257,40),
('2025-01','NTC','PASSENGER',267,42),('2025-02','NTC','PASSENGER',210,38),('2025-03','NTC','PASSENGER',268,37),
('2025-04','NTC','PASSENGER',172,21),('2025-05','NTC','PASSENGER',216,19),('2025-06','NTC','PASSENGER',126,9),
('2025-07','NTC','PASSENGER',36,0),('2025-08','NTC','PASSENGER',26,0),('2025-09','NTC','PASSENGER',9,0),
('2025-10','NTC','PASSENGER',2,0),('2025-12','NTC','PASSENGER',1,0),
]

def compute_splits(seg, vt, max_disb_month=None, label=""):
    data = sorted([r for r in rows if r[1]==seg and r[2]==vt and (max_disb_month is None or r[0]<=max_disb_month)])
    total = sum(r[3] for r in data)
    total_fraud = sum(r[4] for r in data)
    if total == 0:
        return
    # 60/20/20 by loan count, walking oldest->newest
    train_end = int(round(total * 0.60))
    val_end = int(round(total * 0.80))
    splits = {'train':{'n':0,'f':0,'months':[]}, 'val':{'n':0,'f':0,'months':[]}, 'test':{'n':0,'f':0,'months':[]}}
    cum = 0
    for (m, s, v, n, f) in data:
        # assign the whole month to whichever bucket its midpoint falls into
        mid = cum + n/2
        if mid <= train_end:
            b = 'train'
        elif mid <= val_end:
            b = 'val'
        else:
            b = 'test'
        splits[b]['n'] += n
        splits[b]['f'] += f
        splits[b]['months'].append(m)
        cum += n
    print(f"\n{label} {seg}-{vt}  total_mature={total} fraud={total_fraud} ({100*total_fraud/total:.1f}%)")
    for k in ['train','val','test']:
        d = splits[k]
        if d['months']:
            rate = 100*d['f']/d['n'] if d['n'] else 0
            print(f"  {k:5s}: n={d['n']:5d} fraud={d['f']:4d} ({rate:4.1f}%)  months {d['months'][0]}..{d['months'][-1]}")
        else:
            print(f"  {k:5s}: EMPTY")

print("="*70)
print("SCENARIO A  (disbursement_date <= 2025-03)")
print("="*70)
for seg in ['NTC','ETC']:
    for vt in ['CARGO','PASSENGER']:
        compute_splits(seg, vt, max_disb_month='2025-03', label='A')

print("\n" + "="*70)
print("SCENARIO B  (full dataset, no disb filter)")
print("="*70)
for seg in ['NTC','ETC']:
    for vt in ['CARGO','PASSENGER']:
        compute_splits(seg, vt, max_disb_month=None, label='B')
