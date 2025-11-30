import numpy as np
import torch.nn as nn
import torch
from src import simulation
from src import st_grid
from src import path_finding
from src.point import Point
from generate_data import viz_sim
from src.policyCNN import PolicyCNN
import copy

offsets = [
    Point([0, 0]),
    Point([-1, -1]),
    Point([-1, 0]),
    Point([-1, 1]),
    Point([0, 1]),
    Point([1, 1]),
    Point([1, 0]),
    Point([1, -1]),
    Point([0, -1])
]

# technically not correct bc free space in curr timestep could be taken in next timestep
# TODO: fix this bug described above later
def valid_pose(pose, occ_grid):
    if pose[0] < 0 or pose[0] >= occ_grid.h or pose[1] < 0 or pose[1] >= occ_grid.w:
        return False
    idx = occ_grid.point2idx(pose)
    if occ_grid.near_obstacle(idx):
        return False
    return True

def main():
    np.random.seed(1)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Using device:", device)
    h = 64
    w = 64
    time_steps = 100
    num_spatial_nodes = h*w
    sim = simulation.Simulation(h, w)

    IN_CHANNELS = 4
    NUM_ACTIONS = 9
    model = PolicyCNN(IN_CHANNELS, NUM_ACTIONS)
    model.load_state_dict(torch.load("cnn_model_epoch_27.pt", map_location=device))
    model.to(device)
    model.eval()

    max_object_size = np.random.randint(1, h//4)
    num_obstacles = np.random.randint(0, h//2)
    occ_grids = sim.simulate(time_steps=time_steps, max_object_size=max_object_size, num_obstacles=num_obstacles)
    stgrid = st_grid.ST_grid(occ_grids)
    start = np.random.randint(0, num_spatial_nodes)
    goal = np.random.randint(0, num_spatial_nodes)
    goal_p = occ_grids[0].idx2point(goal)
    start_p = occ_grids[0].idx2point(start)
    while start == goal:
        goal = np.random.randint(0, num_spatial_nodes)
    #astar_path, valid = path_finding.st_a_star(stgrid, start, goal)
    #if valid:
    ys, xs = np.meshgrid(np.arange(h), np.arange(w), indexing='ij')
    goal_dx = (goal_p[0] - xs) / w
    goal_dy = (goal_p[1] - ys) / h
    curr_pose = start_p
    policy_path = [curr_pose]
    path_found = False
    print(f"start: {start_p}")
    print(f"goal: {goal_p}")
    for occ_grid in occ_grids:
        agent_mask = np.zeros((h, w))
        agent_mask[curr_pose[0], curr_pose[1]] = 1
        curr_stack = np.stack([occ_grid.grid, agent_mask, goal_dx, goal_dy], axis=0)
        curr_state = torch.from_numpy(curr_stack).float().unsqueeze(0).to(device)
        with torch.no_grad():
            logits = model(curr_state)[0]
            sorted_logits, indices = torch.sort(logits, descending=True)
            action_found = False
            for i in range(sorted_logits.shape[0]):
                action = indices[i]
                next_pose = curr_pose + offsets[action]
                if valid_pose(next_pose, occ_grid):
                    action_found = True
                    break
            if not action_found:
                print("no action to take from policy")
                break
            curr_pose = curr_pose + offsets[action]
            policy_path.append(curr_pose)
            if curr_pose == goal_p:
                path_found = True
                break
    if path_found:
        print("policy path found!")
    else:
        print("policy path not found")
    viz_sim(stgrid, start_p, goal_p, policy_path)


if __name__ == "__main__":
    main()