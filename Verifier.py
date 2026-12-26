import numpy as np

train_data = np.memmap("train.bin", dtype=np.uint16, mode="r")
val_data   = np.memmap("val.bin",   dtype=np.uint16, mode="r")

print(f"Train tokens: {len(train_data):,}")
print(f"Val tokens:   {len(val_data):,}")
print(f"Min ID: {train_data.min()}, Max ID: {train_data.max()}")
print(f"First 10 tokens: {train_data[:10]}")