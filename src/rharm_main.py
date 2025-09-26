#!/usr/bin/env python3

import os
import csv
import json
import time
import math
import rospy
import random
import rospkg
import actionlib
import numpy as np
import networkx as nx
from rharm_algorithms import best_path_astar, astar_heuristic
from move_base_msgs.msg import MoveBaseAction, MoveBaseGoal
from actionlib_msgs.msg import GoalStatus, GoalStatusArray
from geometry_msgs.msg import PoseStamped, Quaternion, PoseWithCovarianceStamped
from tf.transformations import quaternion_from_euler, euler_from_quaternion
from std_msgs.msg import String


class Patroller():

    def __init__(self):

        rospy.init_node('Robot_Main')
        rp = rospkg.RosPack()
        
        adjacency_json = rospy.get_param('~adjacency')
        route = rospy.get_param('~route')
        
        self.pkg_path = rp.get_path('rharm')
        self.id = int(rospy.get_param('~robot_name'))
        self.goal_idx = rospy.get_param('~start_node')
        self.n_agents = rospy.get_param('~n_agents')

        self.server_pub = rospy.Publisher('/server_pub', String, queue_size=10) 
        self.server_sub = rospy.Subscriber('/server_sub', String, self.server_callback)

        with open(self.pkg_path + '/waypoints/' + adjacency_json, 'r') as f:
            self.adjacency_dict = json.load(f)

        self.pose_seq = self.load_csv((self.pkg_path + '/waypoints/' + route))
        self.n_nodes = len(self.pose_seq)
        rospy.loginfo(f"Loaded {self.n_nodes} waypoints, starting at node {self.goal_idx}")

        self.client = actionlib.SimpleActionClient('move_base', MoveBaseAction)
        rospy.loginfo("Waiting for move_base action server...")
        wait = self.client.wait_for_server(rospy.Duration(0.0))
        if not wait:
            rospy.logerr("Action server not available!")
            rospy.signal_shutdown("Action server not available!")
            return
        rospy.loginfo("Connected to move base server")

        # Initiate status subscriber
        self.status_subscriber = rospy.Subscriber(
            "/move_base/status", GoalStatusArray, self.status_cb
        )
        
        # Message server subscriber and publisher
        self.server_pub = rospy.Publisher('/server_pub', String, queue_size=10) 
        self.server_sub = rospy.Subscriber('/server_sub', String, self.server_callback)
        
        self.digraph = self.create_graph(self.adjacency_dict)
        self.nodes = sorted(self.digraph.nodes())
        self.distances = nx.floyd_warshall(self.digraph)
        self.dist_matrix = np.array([[self.distances[u][v] for v in self.nodes] for u in self.nodes])
        self.adjacency_matrix = nx.to_numpy_array(self.digraph, weight='weight', nodelist=sorted(self.digraph.nodes()))
        
        self.target_ids =  [i for i in range(1, self.n_agents + 1) if i != self.id]
        self.other_agent_announced_paths = [[] for _ in range(self.n_nodes)]
        self.idleness_logs = np.zeros(self.n_nodes)
        self.last_visited = None
        self.utility_horizon = 40
        
        self.log_count = 0
        self.start_time = time.time()
        self.last_visited_times = np.ones(self.n_nodes) * self.start_time
        
        self.timer = rospy.Timer(rospy.Duration(1 / 10.0), self.update_beleifs)
        
        self.pose_sub = rospy.Subscriber(
            '/amcl_pose',
            PoseWithCovarianceStamped,
            self.pose_callback,
        )
        
        self.log_file_pos = os.path.join(self.pkg_path, "logs", f"robot_{self.id}_positions.csv")
        os.makedirs(os.path.dirname(self.log_file_pos), exist_ok=True)

        with open(self.log_file_pos, 'w') as f:
            f.write("timestamp,x,y,theta_deg\n")
            
        self.log_file_idle = os.path.join(self.pkg_path, "logs", f"robot_{self.id}_idleness.csv")
        os.makedirs(os.path.dirname(self.log_file_idle), exist_ok=True)
        
        header = ["time"] + [f"node_{i}" for i in range(self.n_nodes)]
        with open(self.log_file_idle, 'w') as f:
            f.write(",".join(header) + "\n")

        self.state_patrolling()
        
        
    def pose_callback(self, msg):
        
        x = msg.pose.pose.position.x
        y = msg.pose.pose.position.y
        orientation = msg.pose.pose.orientation
        
        euler = euler_from_quaternion([
            orientation.x,
            orientation.y,
            orientation.z,
            orientation.w
        ])
        theta_deg = math.degrees(euler[2])
        
        elapsed_time = time.time() - self.start_time
        
        with open(self.log_file_pos, 'a') as f:
            f.write(f"{elapsed_time:.4f},{x:.4f},{y:.4f},{theta_deg:.2f}\n")
            
        with open(self.log_file_idle, 'a') as f:
            row = [f"{elapsed_time:.4f}"] + [f"{val:.4f}" for val in self.idleness_logs]
            f.write(",".join(row) + "\n")
        
        
    def update_beleifs(self, event):
        
        self.idleness_logs = time.time() - self.last_visited_times
            
        if self.log_count % 10 == 0:
            rospy.loginfo("Idleness Log:\n" + ", ".join(f"Node {i} : Idle {val:.5f}" for i, val in enumerate(self.idleness_logs)))     

        self.log_count += 1
        
        
    def load_csv(self, path):
        
        waypoints = []
        with open(path, 'r') as f:
            reader = csv.reader(f)
            
            for row in reader:
                x = float(row[0])
                y = float(row[1])
                theta_deg = float(row[2])
                theta_rad = math.radians(theta_deg)
                
                q = quaternion_from_euler(0, 0, theta_rad)
                
                pose = PoseStamped()
                pose.header.frame_id = "map"
                pose.pose.position.x = x
                pose.pose.position.y = y
                pose.pose.orientation = Quaternion(*q)
                
                waypoints.append(pose)
                
        return waypoints
    
    
    def create_graph(self, data):
        
        G = nx.DiGraph()
        
        # Add nodes with positions
        for node_id, node in data.items():
            nid = int(node_id)
            x, y = node["position"]["x"], node["position"]["y"]
            G.add_node(nid, pos=(x, y))

        # Add weighted edges
        for node_id, node in data.items():
            src = int(node_id)
            x1, y1 = node["position"]["x"], node["position"]["y"]
            for neigh in node["neighbours"]:
                # Get neighbour position
                neigh_id = int(neigh)
                if str(neigh_id) in data:
                    x2, y2 = data[str(neigh_id)]["position"]["x"], data[str(neigh_id)]["position"]["y"]
                    distance = math.dist((x1, y1), (x2, y2))
                    G.add_edge(src, neigh_id, weight=distance)
        
        return G
        

    def status_cb(self, msg): 
        
        status = self.client.get_state()

        if status == 3:
            print("Action_Server_Status: " + str(status))
            self.client.stop_tracking_goal()
            rospy.loginfo("GOING TO WAYPOINT STATE")
            self.state_at_waypoint()
        elif status == 4:
            print("Action_Server_Status: " + str(status))
            self.client.stop_tracking_goal()
            rospy.loginfo("Aborting navigation, moving to next waypoint")
            self.continue_patrol()


    def server_callback(self, msg):
        
        data = json.loads(msg.data)
        rospy.loginfo("Received message from server")
        
        if data["type"] == "ArrivedAtNode": 
            
            if data["source"] != self.id:
                
                msgsource = data["source"]
                msgintent = data["message"][0]
                msgbest = data["best_path"]
                rospy.loginfo(f"Updating intention log with agent {msgsource} and node {msgintent}")
                
                self.idleness_logs[msgintent] = time.time() - self.last_visited_times[msgintent]
                self.other_agent_announced_paths[msgsource] = msgbest
                #update idleness log for full sebs implementation here :) 


    def arrivedAtNodeMessage(self, targets, position, best_path):
        
        Message = { 
                'source': self.id,
                'type': "ArrivedAtNode",
                'targets': targets,
                'message': (position, self.goal_idx),
                'best_path': best_path
            }
        self.server_pub.publish(json.dumps(Message))
        
        rospy.loginfo("ArrivedAtNodeMessage Sent!")

    def state_patrolling(self):
        
        goal = MoveBaseGoal()
        goal.target_pose.header.frame_id = "map"
        goal.target_pose.header.stamp = rospy.Time.now()
        goal.target_pose.pose = self.pose_seq[self.goal_idx].pose
        rospy.loginfo(f"SENDING goal_idx {self.goal_idx}")
        self.client.send_goal(goal)
        rospy.loginfo("==========* GOAL SENT *==========")
        

    def state_at_waypoint(self):
        
        rospy.loginfo("At waypoint")
        self.last_visited = self.goal_idx
        self.last_visited_times[self.goal_idx] = time.time()
        self.idleness_logs[self.goal_idx] = time.time() - self.last_visited_times[self.goal_idx]
        rospy.loginfo("Goal pose " + str(self.goal_idx) + " reached")
        rospy.loginfo("Sending messages. Updating Decision")
        
        self.continue_patrol()
    

    def continue_patrol(self):

        position = self.goal_idx
        neighbours = self.adjacency_dict[str(position)]["neighbours"]
        rospy.loginfo(f"Neighbours = {neighbours}")
        
        best_path = self.make_decision()
        
        # Fallback if path has only current node
        if len(best_path) == 1:
            self.goal_idx = random.choice(neighbours)
            rospy.loginfo("Choosing Randomly")
        else:
            self.goal_idx = best_path[1][0]  # second node in path
            rospy.loginfo("Choosing Best")
            
        self.arrivedAtNodeMessage(None, position, best_path)
        self.state_patrolling()
            
            
    def make_decision(self):
        
        projected_node_visit_times = [[] for _ in range(self.n_nodes)]
            
        for path in self.other_agent_announced_paths:
            for n in path:
                projected_node_visit_times[n[0]].append(n[1])  # adjust if indexing differs

        # Sort each node's visit times
        for q in projected_node_visit_times:
            q.sort()

        # Trim projected visits to current timestep
        for q in projected_node_visit_times:
            while q and q[0] < time.time():
                q.pop(0)

        
        self.current_pos = self.goal_idx
        
        best_path, reward = best_path_astar(astar_heuristic, self, projected_node_visit_times)
        
        return best_path
    

                    
if __name__ == '__main__':
    try: 

        Patroller()
        rospy.spin()

    except rospy.ROSInterruptException:
        rospy.loginfo("Navigation finished.")
        
        
    
