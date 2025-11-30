import numpy as np
from src import policyCNN

import torch.nn as nn
import torch
from torch.utils.data import TensorDataset, DataLoader
import torch.optim as optim
import matplotlib.pyplot as plt


# things to try:
# he init

def train_epoch(model, loader, opt, criterion, device):
    model.train()
    total_loss = 0.0
    total_correct = 0
    total = 0

    for xb, yb in loader:
        xb = xb.to(device)
        yb = yb.to(device)

        opt.zero_grad()
        logits = model(xb)             # shape (B, num_actions)
        loss = criterion(logits, yb)   # CE loss

        loss.backward()
        opt.step()

        total_loss += loss.item() * xb.size(0)

        preds = logits.argmax(dim=1)
        total_correct += (preds == yb).sum().item()
        total += xb.size(0)

    avg_loss = total_loss / total
    acc = total_correct / total
    return avg_loss, acc

@torch.no_grad()
def eval_model(model, loader, criterion, device):
    model.eval()
    total_loss = 0.0
    total_correct = 0
    total = 0

    for xb, yb in loader:
        xb = xb.to(device)
        yb = yb.to(device)

        logits = model(xb)
        loss = criterion(logits, yb)

        total_loss += loss.item() * xb.size(0)
        preds = logits.argmax(dim=1)
        total_correct += (preds == yb).sum().item()
        total += xb.size(0)

    avg_loss = total_loss / total
    acc = total_correct / total
    return avg_loss, acc

def train(model, train_loader, val_loader, opt, criterion, device, num_epochs=10, plot_curves=True):
    epochs = np.arange(num_epochs)
    train_losses = np.zeros(num_epochs)
    val_losses = np.zeros(num_epochs)
    train_accs = np.zeros(num_epochs)
    val_accs = np.zeros(num_epochs)

    best_val_acc = -1
    best_state = model.state_dict().copy()
    best_epoch = 0
    for epoch in range(num_epochs):
        train_loss, train_acc = train_epoch(model, train_loader, opt, criterion, device)
        val_loss, val_acc = eval_model(model, val_loader, criterion, device)
        train_losses[epoch] = train_loss
        val_losses[epoch] = val_loss
        train_accs[epoch] = train_acc
        val_accs[epoch] = val_acc
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_state = model.state_dict().copy()
            best_epoch = epoch

        print(f"Epoch {epoch:02d}: "
          f"train_loss={train_loss:.4f}, train_acc={train_acc:.3f}, "
          f"val_loss={val_loss:.4f}, val_acc={val_acc:.3f}")
    torch.save(best_state, f"cnn_model_epoch_{best_epoch}.pt")

    if plot_curves:
        plt.figure()
        plt.scatter(epochs, train_losses, color='blue', label='Training Loss')
        plt.scatter(epochs, val_losses, color='red', label='Val Loss')
        plt.xlabel("Epoch")
        plt.ylabel("Loss")
        plt.legend()
        plt.savefig("losses.png")
        plt.close()

        plt.figure()
        plt.scatter(epochs, train_accs, color='blue', label='Training Acc')
        plt.scatter(epochs, val_accs, color='red', label='Val Acc')
        plt.xlabel("Epoch")
        plt.ylabel("Acc")
        plt.legend()
        plt.savefig("accs.png")
        plt.close()

def label_counts(labels, num_labels):
    counts = []
    for i in range(num_labels):
        counts.append(np.sum(labels == i))
    return counts


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Using device:", device)
    train_npz = np.load("train_dataset_12371_exs.npz")
    X_train = train_npz["inputs"]     # shape (N_train, C, H, W)
    y_train = train_npz["labels"]     # shape (N_train,)
    train_counts = label_counts(y_train, 9)
    print("train counts")
    print(train_counts)
    val_npz = np.load("val_dataset_3093_exs.npz")
    X_val = val_npz["inputs"]
    y_val = val_npz["labels"]
    val_counts = label_counts(y_val, 9)
    print("val counts")
    print(val_counts)

    print("Train inputs:", X_train.shape)
    print("Train labels:", y_train.shape)
    print("Val inputs:", X_val.shape)
    print("Val labels:", y_val.shape)

    X_train_t = torch.from_numpy(X_train).float()
    y_train_t = torch.from_numpy(y_train).long()

    X_val_t = torch.from_numpy(X_val).float()
    y_val_t = torch.from_numpy(y_val).long()

    # X_small = X_train_t[:256]
    # y_small = y_train_t[:256]
    # X_train_t = X_small
    # y_train_t = y_small

    # X_val_t = X_small
    # y_val_t = y_small

    batch_size = 64

    train_ds = TensorDataset(X_train_t, y_train_t)
    val_ds  = TensorDataset(X_val_t,  y_val_t)

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    val_loader  = DataLoader(val_ds,  batch_size=batch_size, shuffle=False)

    in_channels = X_train_t.shape[1]
    print(in_channels)
    
    num_actions = int(y_train_t.max().item()) + 1   # should be 9

    model = policyCNN.PolicyCNN(in_channels, num_actions).to(device)

    loss_fxn = nn.CrossEntropyLoss()       # for classification on action IDs
    optimizer = optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-4)

    train(model, train_loader, val_loader, optimizer, loss_fxn, device, 30)

if __name__ == "__main__":
    main()

'''
Ok so here is training framework:
start given n (s_t_grid, path_seq) training pairs
s_t_grid is of shape K x h x w, where K is number of timesteps 
action space is size 9

Simulation structure
1. Run sim
-must model object transitions
-as you go, append current map frames to list
2. perform A*
-actions
    -ok so with no restrictions, we could move to any of the 26 cubes around us, but there are restrictions
    -action restrictions are 
        -have to move forward in time - so we can only move to the 9 cubes in the next timestep
            -technically A* should still be optimal with this restriction since it can just be modelled as a directed edge (i.e. there are directed edges from t to t-1 nodes that are 1 (or sqrt(2)) spatial units away, but not vice versa) (can only move to nodes forward in time, not back)
        -cant move into an occupied cell (everything is "static" since we are traversing through time as well)
    -euclidean heuristic to goal in 2D space (i.e. euclidean dist is dist to goal of curr timestep, since recall goal is a line in space time)

Generate training data:
0. make list of training examples
1. run n simulations (simulations may have different time dimensions)
2. for a given simulation with T timesteps, generate (k prev frames + curr frame + goal map, action_id) pairs and add to list of training examples (these will be inputted into model)
3. shuffle training example list
4. now can train

Model: CNN 

model inputs:
    past k frames - k x h x w - MAYBE K SHOULD BE 1 SINCE DYNAMICS ARE MARKOVIAN (ONLY DEPEND ON PREV ACTION)
        - To ensure constant input size, if we dont have k prev frames, (say only r frames), then append frame 0 k-r times to start of tensor (equivalent of saying world is just static before first frame)
    curr frame - h x w
    FOR EACH FRAME ALSO INCLUDE MASK OF WHERE AGENT IS
    goal encoded as vector field point to goal (3 layer tensor with one layer being magnitude/potential (from gaussian or 1/(1+euclid_dist)), and other 2 being x and y component of unit vec pointing towards goal) - 3 x h x w
    total input: these stacked in a (k+1+3) x h x w tensor 

model outputs:
    -logits over actions (9)
        -before passing logits into cross entropy, find any invalid actions (based on current state in current frame) and set their logits to -inf
        -invalid actions include any states around me that are currently occupied, or that are one action away from an object (i.e. an object could move into that state with a single action - THIS INCLUDES DOING NOTHING ACTION - bc if an object is beside me, I must move)
        OR any actions that go off the map ofc

model loss:
    cross entropy between predicted action vector and true best action (scalar input indicating index of correct class label) we get from path_seq

Further modifications:
-only consider local window around you rather than entire grid to make more efficient as input to model
    -so rather than (k+1+3 x h x w) I have ()
-maybe ConvLSTM later to better account for temporal component
-add future predictions for some horizon h what occ map may look like as model input


'''

