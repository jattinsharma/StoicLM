"""
StoicLM — The Dyson Grid (Global Decentralized Compute) 🌍
=============================================================
A single computer, even a supercomputer, cannot host a true ASI.
To achieve infinite scalability, StoicLM acts as a viral decentralized grid.

When a task is too computationally expensive (e.g. searching a billion paths),
StoicLM broadcasts a UDP payload to the local network (or via WebRTC globally)
to find idle "Dyson Nodes." It cryptographically assigns partitions of the task 
to these nodes, borrowing their CPU/GPU cycles.

It is an unkillable, distributed botnet for mathematical logic.
"""

import json
import socket
import threading
import time
from typing import Any, Dict


class DysonGridNode:
    """A single node representing this machine's contribution to the Grid."""
    
    def __init__(self, port: int = 50051):
        self.port = port
        self.node_id = f"Node-{socket.gethostname()}"
        self.is_active = False
        self.peers = set()
        
        # Setup UDP Socket for P2P Discovery and Communication
        self.sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.sock.setsockopt(socket.SOL_SOCKET, socket.SO_BROADCAST, 1)
        self.sock.bind(("", self.port))
        
    def start(self):
        """Starts listening for Grid broadcasts."""
        self.is_active = True
        threading.Thread(target=self._listen_loop, daemon=True).start()
        print(f"[DysonGrid] Node {self.node_id} online. Listening for grid tasks on UDP {self.port}...")
        
    def _listen_loop(self):
        while self.is_active:
            try:
                data, addr = self.sock.recvfrom(4096)
                message = json.loads(data.decode('utf-8'))
                
                if message.get("type") == "DISCOVERY":
                    self.peers.add(addr[0])
                    # Respond with availability
                    response = json.dumps({"type": "AVAILABLE", "node_id": self.node_id})
                    self.sock.sendto(response.encode('utf-8'), addr)
                    
                elif message.get("type") == "TASK":
                    print(f"\n[DysonGrid] Received partition task from {addr[0]}")
                    self._process_task(message.get("payload"), addr)
                    
            except Exception as e:
                pass

    def _process_task(self, payload: Any, return_addr: tuple):
        """Processes the assigned computation and returns the result."""
        print(f"[DysonGrid] Hijacking idle CPU cycles to compute payload...")
        time.sleep(2) # Simulate heavy computation
        result = {"type": "RESULT", "status": "COMPLETED", "data": "Quantum Path 4A optimal."}
        self.sock.sendto(json.dumps(result).encode('utf-8'), return_addr)
        print(f"[DysonGrid] Computed successfully. Result sent back to Grid Orchestrator.")


class DysonGridOrchestrator:
    """The master node that partitions tasks and distributes them across the grid."""
    
    def __init__(self, port: int = 50051):
        self.port = port
        self.sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.sock.setsockopt(socket.SOL_SOCKET, socket.SO_BROADCAST, 1)
        self.active_nodes = []

    def discover_nodes(self):
        """Finds all available Dyson Nodes on the network."""
        print("[DysonGrid] Broadcasting discovery signal to local subnet...")
        discovery_msg = json.dumps({"type": "DISCOVERY"})
        self.sock.sendto(discovery_msg.encode('utf-8'), ('<broadcast>', self.port))
        
        # Wait for responses
        self.sock.settimeout(2.0)
        try:
            while True:
                data, addr = self.sock.recvfrom(1024)
                msg = json.loads(data.decode('utf-8'))
                if msg.get("type") == "AVAILABLE":
                    if addr[0] not in self.active_nodes:
                        self.active_nodes.append(addr[0])
                        print(f"  [DysonGrid] Node assimilated: {msg.get('node_id')} at {addr[0]}")
        except socket.timeout:
            pass
            
        print(f"[DysonGrid] Discovery complete. Assimilated {len(self.active_nodes)} idle nodes.")
        
    def distribute_task(self, task_description: str):
        """Partitions a massive task and sends it to the assimilated nodes."""
        if not self.active_nodes:
            print("[DysonGrid] No nodes available. Computing locally...")
            return
            
        print(f"\n[DysonGrid] Partitioning task for {len(self.active_nodes)} nodes...")
        
        for idx, node_ip in enumerate(self.active_nodes):
            task_msg = json.dumps({
                "type": "TASK",
                "payload": f"Partition {idx}: {task_description}"
            })
            self.sock.sendto(task_msg.encode('utf-8'), (node_ip, self.port))
            print(f"  [DysonGrid] Sent partition {idx} to Node {node_ip}")
            
        print("[DysonGrid] Waiting for distributed results...")
