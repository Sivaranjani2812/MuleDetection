import pandas as pd
import numpy as np
import random
import json
from datetime import datetime, timedelta

random.seed(42)
np.random.seed(42)

# ─────────────────────────────────────────
# CONFIG
# ─────────────────────────────────────────
NUM_ACCOUNTS    = 100
NUM_DEVICES     = 40
NUM_TRANSACTIONS = 500
MULE_ACCOUNTS   = 20   # accounts that are mules

# ─────────────────────────────────────────
# 1. Create Accounts
# ─────────────────────────────────────────
accounts = [f"A{str(i).zfill(3)}" for i in range(1, NUM_ACCOUNTS + 1)]
devices  = [f"DEV{str(i).zfill(3)}" for i in range(1, NUM_DEVICES + 1)]

# First 20 accounts are mules; they share devices
mule_set    = set(accounts[:MULE_ACCOUNTS])
normal_set  = set(accounts[MULE_ACCOUNTS:])

# Mules share a small pool of devices (makes them linkable)
mule_devices   = devices[:8]
normal_devices = devices[8:]

def get_device(account):
    if account in mule_set:
        return random.choice(mule_devices)
    return random.choice(normal_devices)

# ─────────────────────────────────────────
# 2. Generate Transactions
# ─────────────────────────────────────────
start_time = datetime(2024, 1, 1)
records = []

for i in range(NUM_TRANSACTIONS):
    # Mule behaviour: mules send/receive more among themselves
    if random.random() < 0.45:           # mule ↔ mule chain
        sender   = random.choice(list(mule_set))
        receiver = random.choice(list(mule_set - {sender}))
        amount   = round(random.uniform(100, 4999), 2)   # stay below reporting threshold
    elif random.random() < 0.25:         # normal → mule (money enters mule network)
        sender   = random.choice(list(normal_set))
        receiver = random.choice(list(mule_set))
        amount   = round(random.uniform(5000, 50000), 2)
    else:                                # normal ↔ normal
        sender   = random.choice(list(normal_set))
        receiver = random.choice(list(normal_set - {sender}))
        amount   = round(random.uniform(200, 30000), 2)

    timestamp = start_time + timedelta(
        days=random.randint(0, 180),
        hours=random.randint(0, 23),
        minutes=random.randint(0, 59)
    )

    records.append({
        "txn_id"   : f"TXN{str(i+1).zfill(5)}",
        "sender"   : sender,
        "receiver" : receiver,
        "amount"   : amount,
        "timestamp": timestamp.strftime("%Y-%m-%d %H:%M:%S"),
        "device_id": get_device(sender),
        "channel"  : random.choice(["UPI", "NEFT", "IMPS", "Card", "Crypto"]),
    })

df_txn = pd.DataFrame(records)

# ─────────────────────────────────────────
# 3. Account metadata
# ─────────────────────────────────────────
account_meta = []
for acc in accounts:
    is_mule = 1 if acc in mule_set else 0
    account_meta.append({
        "account_id"    : acc,
        "account_type"  : random.choice(["Savings", "Current"]),
        "age_days"      : random.randint(10, 60) if is_mule else random.randint(100, 3000),
        "kyc_verified"  : random.choice([0, 1]) if is_mule else 1,
        "is_mule"       : is_mule
    })

df_meta = pd.DataFrame(account_meta)

# ─────────────────────────────────────────
# 4. Save
# ─────────────────────────────────────────
df_txn.to_csv("data/transactions.csv", index=False)
df_meta.to_csv("data/account_meta.csv", index=False)

print(f"✅ Transactions : {len(df_txn)}")
print(f"✅ Accounts     : {len(df_meta)}  ({MULE_ACCOUNTS} mules)")
print("✅ Saved to data/")
