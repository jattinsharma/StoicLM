"""
StoicLM — The Hive Mind (Decentralized P2P Swarm)
===================================================
Allows multiple StoicLM instances on the same local network to discover
each other, pool their hardware resources, and share tasks.

If a lightweight agent is running on a laptop but encounters a massive
coding task, it can seamlessly offload that specific TaskNode to a desktop
node with a massive GPU.

Architecture:
    - UDP Broadcast for Peer Discovery (Heartbeats).
    - Maintains a registry of active peers and their hardware capabilities.
    - Exposes a standard HTTP endpoint (`/api/swarm/offload`) to accept
      TaskNodes from remote peers.
"""

from __future__ import annotations

import json
import socket
import threading
import time
from dataclasses import dataclass, asdict
from typing import Dict, Optional

@dataclass
class SwarmPeer:
    ip: str
    port: int
    hostname: str
    model_size: str
    gpu_vram_gb: float
    last_seen: float

class HiveMindNode:
    """Manages P2P discovery and task delegation."""

    def __init__(self, port: int = 8000, broadcast_port: int = 8001):
        self.port = port
        self.broadcast_port = broadcast_port
        self.peers: Dict[str, SwarmPeer] = {}
        self.running = False
        self._listener_thread: Optional[threading.Thread] = None
        self._broadcaster_thread: Optional[threading.Thread] = None
        
        # Local hardware profile (mocked for simplicity here)
        import platform
        self.hostname = platform.node()
        self.model_size = "stoic-3b"  # Should pull from config
        self.gpu_vram_gb = 16.0       # Should detect via PyTorch/pynvml

    def start(self) -> None:
        """Start UDP discovery."""
        self.running = True
        
        self._listener_thread = threading.Thread(target=self._listen_for_peers, daemon=True)
        self._listener_thread.start()
        
        self._broadcaster_thread = threading.Thread(target=self._broadcast_presence, daemon=True)
        self._broadcaster_thread.start()
        
        print(f"[HiveMind] Node started on port {self.port}. Broadcasting on UDP {self.broadcast_port}.")

    def stop(self) -> None:
        self.running = False

    def get_best_peer(self) -> Optional[SwarmPeer]:
        """Find the most powerful active peer to offload to."""
        self._cleanup_stale_peers()
        if not self.peers:
            return None
        
        # Sort by VRAM (largest first)
        sorted_peers = sorted(self.peers.values(), key=lambda p: p.gpu_vram_gb, reverse=True)
        return sorted_peers[0]

    def _cleanup_stale_peers(self) -> None:
        """Remove peers we haven't heard from in 15 seconds."""
        now = time.time()
        stale = [ip for ip, peer in self.peers.items() if now - peer.last_seen > 15]
        for ip in stale:
            print(f"[HiveMind] Peer {self.peers[ip].hostname} ({ip}) disconnected.")
            del self.peers[ip]

    def _broadcast_presence(self) -> None:
        """Announce this node to the local network every 5 seconds."""
        sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_BROADCAST, 1)
        
        payload = {
            "type": "STOIC_HEARTBEAT",
            "port": self.port,
            "hostname": self.hostname,
            "model_size": self.model_size,
            "gpu_vram_gb": self.gpu_vram_gb
        }
        data = json.dumps(payload).encode("utf-8")
        
        while self.running:
            try:
                # 255.255.255.255 is the local broadcast address
                sock.sendto(data, ("<broadcast>", self.broadcast_port))
            except Exception:
                pass
            time.sleep(5)

    def _listen_for_peers(self) -> None:
        """Listen for heartbeats from other nodes."""
        sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        # Allow multiple instances to bind to this port (useful for local testing)
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        # Windows requires binding to empty string for broadcast
        sock.bind(("", self.broadcast_port))
        sock.settimeout(2.0)
        
        my_ip = socket.gethostbyname(socket.gethostname())
        
        while self.running:
            try:
                data, addr = sock.recvfrom(1024)
                ip = addr[0]
                
                # Ignore our own broadcasts
                if ip == my_ip or ip == "127.0.0.1":
                    continue
                    
                payload = json.loads(data.decode("utf-8"))
                if payload.get("type") == "STOIC_HEARTBEAT":
                    if ip not in self.peers:
                        print(f"[HiveMind] Discovered new peer: {payload['hostname']} ({ip})")
                        
                    self.peers[ip] = SwarmPeer(
                        ip=ip,
                        port=payload["port"],
                        hostname=payload["hostname"],
                        model_size=payload["model_size"],
                        gpu_vram_gb=payload["gpu_vram_gb"],
                        last_seen=time.time()
                    )
            except socket.timeout:
                continue
            except Exception as e:
                pass
