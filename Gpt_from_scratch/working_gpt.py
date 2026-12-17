from pathlib import Path
import torch



#making it work with any change in the input.txt file
file_path = Path(__file__).parent / "input.txt"


#access the text file and read it
with open(file_path, "r", encoding="utf-8") as f:
    text = f.read()
chars = sorted(list(set(text)))
vocab_size = len(chars)


#encoding and decoding logic
stoi = {ch: i for i, ch in enumerate(chars)}
itos = {i: ch for i, ch in enumerate(chars)}
encode = lambda s: [stoi[c] for c in s]
decode = lambda l: ''.join([itos[i] for i in l])
data = torch.tensor(encode(text), dtype=torch.long)
#print(data.shape, data.dtype)
#print(data[:1000])


# Split the data into train and validation sets
n=int(0.9 * len(data))
train_data = data[:n]
val_data = data[n:]


#implementation of  parted sets
block_size = 8
train_data = train_data[:block_size+1]
x=train_data[:block_size]
y=train_data[1:block_size+1]
for t in range(block_size):
    context = x[:t+1]
    target = y[t]
    #print(f"when input is {context} the target: {target}")

torch.manual_seed(1337)
batch_size = 4
block_size = 8

device = 'cuda' if torch.cuda.is_available() else 'cpu'

def get_batch(split):
    data = train_data if split == 'train' else val_data
    ix = torch.randint(len(data) - block_size, (batch_size,))
    x = torch.stack([data[i:i+block_size] for i in ix])
    y = torch.stack([data[i+1:i+block_size+1] for i in ix])
    x, y = x.to(device), y.to(device)
    return x, y

xb , yb = get_batch('train')
#print("inputs: " )
#print(xb.shape)
#print(xb)
#print("targets: ")
#print(yb.shape)
#print(yb)
