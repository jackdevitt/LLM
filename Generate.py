import torch
from model import Model
# from tokenizers import Tokenizer  # <-- replace with your tokenizer import

if torch.cuda.is_available():
    device = "cuda"
elif hasattr(torch, "xpu") and torch.xpu.is_available():
    device = "xpu"
else:
    device = "cpu"

model = Model().to(device)
model.load_state_dict(torch.load("mini_llm.pt", map_location=device, weights_only=True))
model.eval()

prompt = "Once upon a time"
token_ids = [1, 2, 3]

x = torch.tensor([token_ids], dtype=torch.long, device=device)

# 3. Generate and decode
out = model.generate(x, max_new_tokens=100, temperature=0.8, top_k=50)
generated_ids = out[0].tolist()

print(generated_ids)
# print(tokenizer.decode(generated_ids))    # <-- your tokenizer's decode call