import math
import time
import heapq
import itertools
import numpy as np


def best_path_astar(h, agent, projected_node_visit_times):
    
    start_time = time.time()
    horizon_length = agent.utility_horizon
    idlenesses = agent.idleness_logs

    adj = np.ceil(agent.adjacency_matrix)
    n_nodes = adj.shape[0]
    end_time = start_time + horizon_length

    counter = itertools.count()
    open_set = []
    initial_path = [(agent.current_pos, start_time)]

    heapq.heappush(open_set, (0.0, next(counter), {"path": initial_path, "r": 0.0}))

    while open_set:
        _, _, current = heapq.heappop(open_set)
        at_node, t = current["path"][-1]
        r = current["r"]

        at_node = int(at_node)

        neighbours = [
            i for i in range(n_nodes)
            if adj[at_node, i] != 0 and t + adj[at_node, i] <= start_time + horizon_length
        ]

        if not neighbours:
            return current["path"], current["r"]

        for target in neighbours:
            w = adj[at_node, target]
            visit_t = t + w

            self_visits = [n[1] for n in current["path"] if n[0] == target]

            real_reward = r + step_reward(
                start_time, end_time, t,
                idlenesses[target], w,
                self_visits, projected_node_visit_times[target]
            )

            heuristic_reward = h(
                target, start_time, end_time, visit_t,
                idlenesses, adj, agent.dist_matrix
            )

            new_path = current["path"] + [(target, visit_t)]
            entry = {"path": new_path, "r": real_reward}
            heapq.heappush(open_set, (-(real_reward + heuristic_reward), next(counter), entry))

    return [(agent.current_pos, start_time)], 0.0


def step_reward(start_time, end_time, current_time, idleness, weight, self_visits, other_visits):
    horizon = end_time - start_time

    alpha = current_time - idleness
    beta = end_time
    arrival_time = current_time + weight

    visits = np.sort(np.concatenate([np.array(self_visits), np.array(other_visits)]))

    for visit in visits:
        if visit <= arrival_time and visit > alpha:
            alpha = visit

    raw_reward = (arrival_time - alpha) * (beta - arrival_time)
    discount_factor = astar_discount(start_time, arrival_time, end_time, horizon)

    return raw_reward * discount_factor


def astar_discount(start_time, arrival_time, end_time, horizon_length):
    x = 0.975
    return x ** (arrival_time - start_time)


def astar_heuristic(start_node, start_time, end_time, current_time, idlenesses, adj, fw_dists):
    remaining_horizon = end_time - current_time
    horizon = end_time - start_time

    # vectorized discount_window
    ts = np.arange(math.floor(current_time), math.floor(end_time) + 1)
    discount_window = np.sum([astar_discount(start_time, t, end_time, horizon) for t in ts])

    n = adj.shape[0]
    edge_rewards_per_second = [0.0]

    reachable_nodes = np.where(fw_dists[start_node, :] <= horizon)[0].tolist()
    reachable_nodes.append(start_node)

    for a in range(len(reachable_nodes)):
        for b in range(a + 1):
            i, j = reachable_nodes[a], reachable_nodes[b]
            if adj[i, j] != 0:
                reward_per_second = (
                    (max(idlenesses[i], idlenesses[j]) + adj[i, j])
                    * (remaining_horizon - adj[i, j])
                    / adj[i, j]
                )
                edge_rewards_per_second.append(reward_per_second)

    return discount_window * max(edge_rewards_per_second)