"""
Grid-world environment with structured rooms and colored objects.

The environment is a grid with 4 connected rooms. Each room contains
colored objects that agents must coordinate to collect. The spatial
structure creates natural meaning for emergent symbols:
  - Objects have colors (red, blue, green, yellow)
  - Rooms have positions (NW, NE, SW, SE)
  - Agents have local views (5x5 patch around their position)
"""

import numpy as np
from typing import Dict, List, Tuple, Optional
from dataclasses import dataclass


@dataclass
class Object:
    color: int        # 0-3: red, blue, green, yellow
    x: int
    y: int
    collected: bool = False


@dataclass
class Agent:
    agent_id: int
    x: int
    y: int
    carrying: Optional[int] = None  # color index if carrying


COLOR_NAMES = ["red", "blue", "green", "yellow"]
COLOR_CHANNELS = {
    0: "red",
    1: "blue",
    2: "green",
    3: "yellow",
}

# Actions: 0=up, 1=down, 2=left, 3=right, 4=stay
ACTION_DELTAS = [(-1, 0), (1, 0), (0, -1), (0, 1), (0, 0)]


class GridWorld:
    """
    A 4-room grid world where agents observe local views and
    must coordinate to collect colored objects.
    
    Layout (12x12 grid, divided into 4 6x6 rooms):
    
        ┌──────┬──────┐
        │ NW   │ NE   │
        │ (0,0)│ (0,6)│
        ├──────┼──────┤
        │ SW   │ SE   │
        │ (6,0)│ (6,6)│
        └──────┴──────┘
    
    Doors connect adjacent rooms at the midpoint of shared walls.
    """
    
    def __init__(self, grid_size: int = 12, num_agents: int = 4,
                 num_objects: int = 4, view_radius: int = 2,
                 max_steps: int = 50, seed: int = 42):
        self.grid_size = grid_size
        self.num_agents = num_agents
        self.num_objects = num_objects
        self.view_radius = view_radius
        self.view_size = 2 * view_radius + 1  # 5x5
        self.max_steps = max_steps
        self.rng = np.random.RandomState(seed)
        
        # Channel layout: 0=walls, 1-4=red/blue/green/yellow objects
        self.num_channels = 5
        
        # Build room structure
        self._build_grid()
    
    def _build_grid(self):
        """Build the base grid with walls and doors."""
        self.wall_grid = np.zeros((self.grid_size, self.grid_size), dtype=np.float32)
        
        # Outer walls
        self.wall_grid[0, :] = 1.0
        self.wall_grid[-1, :] = 1.0
        self.wall_grid[:, 0] = 1.0
        self.wall_grid[:, -1] = 1.0
        
        # Internal walls (with doors at midpoints)
        mid = self.grid_size // 2
        
        # Horizontal wall (row mid)
        for c in range(self.grid_size):
            if c != mid:  # door at midpoint
                self.wall_grid[mid, c] = 1.0
        
        # Vertical wall (col mid)
        for r in range(self.grid_size):
            if r != mid:  # door at midpoint
                self.wall_grid[r, mid] = 1.0
    
    def _room_positions(self) -> List[Tuple[int, int, int, int]]:
        """Return (r_start, r_end, c_start, c_end) for each room."""
        mid = self.grid_size // 2
        return [
            (1, mid - 1, 1, mid - 1),      # NW: rows 1..5, cols 1..5
            (1, mid - 1, mid + 1, self.grid_size - 2),  # NE
            (mid + 1, self.grid_size - 2, 1, mid - 1),  # SW
            (mid + 1, self.grid_size - 2, mid + 1, self.grid_size - 2),  # SE
        ]
    
    def _random_pos_in_room(self, room_idx: int) -> Tuple[int, int]:
        """Get a random walkable position in a room."""
        r_start, r_end, c_start, c_end = self._room_positions()[room_idx]
        r = self.rng.randint(r_start, r_end + 1)
        c = self.rng.randint(c_start, c_end + 1)
        return r, c
    
    def _is_walkable(self, r: int, c: int) -> bool:
        """Check if position is walkable (not a wall)."""
        if r < 0 or r >= self.grid_size or c < 0 or c >= self.grid_size:
            return False
        return self.wall_grid[r, c] == 0.0
    
    def reset(self, object_placement: Optional[List[Tuple[int, int, int]]] = None) -> Dict:
        """
        Reset the environment.
        
        Args:
            object_placement: Optional list of (room_idx, color, position_override)
        
        Returns:
            observations: {agent_id: observation_array}
        """
        self.step_count = 0
        
        # Place agents (one per room initially)
        self.agents = []
        for i in range(self.num_agents):
            r, c = self._random_pos_in_room(i % 4)
            self.agents.append(Agent(agent_id=i, x=c, y=r))
        
        # Place objects (one per color, distributed across rooms)
        self.objects = []
        if object_placement:
            for room_idx, color, pos in object_placement:
                r, c = pos
                self.objects.append(Object(color=color, x=c, y=r))
        else:
            for color in range(self.num_objects):
                room_idx = self.rng.randint(0, 4)
                r, c = self._random_pos_in_room(room_idx)
                self.objects.append(Object(color=color, x=c, y=r))
        
        # Global state: which colors are collected
        self.collected = [False] * self.num_objects
        self.target_color = self.rng.randint(0, self.num_objects)  # shared target
        
        return self._get_observations()
    
    def _get_observations(self) -> Dict[int, np.ndarray]:
        """
        Get local observation for each agent.
        
        Returns a multi-channel grid (view_size x view_size x num_channels):
          - Channel 0: walls
          - Channel 1-4: objects by color
          - Channel 5 (implicit): agent positions (other agents)
        """
        observations = {}
        
        for agent in self.agents:
            obs = np.zeros((self.view_size, self.view_size, self.num_channels),
                          dtype=np.float32)
            
            for dr in range(-self.view_radius, self.view_radius + 1):
                for dc in range(-self.view_radius, self.view_radius + 1):
                    r = agent.y + dr
                    c = agent.x + dc
                    vr = dr + self.view_radius
                    vc = dc + self.view_radius
                    
                    # Walls
                    if r < 0 or r >= self.grid_size or c < 0 or c >= self.grid_size:
                        obs[vr, vc, 0] = 1.0  # out of bounds = wall
                    elif self.wall_grid[r, c] == 1.0:
                        obs[vr, vc, 0] = 1.0
                    
                    # Objects
                    for obj in self.objects:
                        if not obj.collected and obj.y == r and obj.x == c:
                            obs[vr, vc, 1 + obj.color] = 1.0
            
            observations[agent.agent_id] = obs
        
        return observations
    
    def step(self, actions: Dict[int, int]) -> Tuple[Dict, Dict[int, float], bool, Dict]:
        """
        Execute actions for all agents.
        
        Args:
            actions: {agent_id: action_index}
        
        Returns:
            observations, rewards, done, info
        """
        self.step_count += 1
        
        # Move agents
        for agent in self.agents:
            action = actions.get(agent.agent_id, 4)  # default: stay
            dr, dc = ACTION_DELTAS[action]
            new_r = agent.y + dr
            new_x = agent.x + dc
            
            if self._is_walkable(new_r, new_x):
                agent.y = new_r
                agent.x = new_x
        
        # Check object collection (proximity-based)
        rewards = {i: 0.0 for i in range(self.num_agents)}
        new_collections = []
        
        for agent in self.agents:
            for obj in self.objects:
                if not obj.collected and agent.x == obj.x and agent.y == obj.y:
                    if obj.color == self.target_color:
                        obj.collected = True
                        self.collected[obj.color] = True
                        agent.carrying = obj.color
                        # Reward: all agents get reward for any agent's collection
                        for a in self.agents:
                            rewards[a.agent_id] += 10.0
                        new_collections.append(obj.color)
                    else:
                        # Small penalty for wrong color
                        rewards[agent.agent_id] -= 0.5
        
        # Small step penalty to encourage efficiency
        for agent in self.agents:
            rewards[agent.agent_id] -= 0.1
        
        # Check if target collected
        done = self.collected[self.target_color] or self.step_count >= self.max_steps
        
        info = {
            "step": self.step_count,
            "target_color": self.target_color,
            "collected": {i: c for i, c in enumerate(self.collected)},
            "new_collections": new_collections,
            "agent_positions": [(a.x, a.y) for a in self.agents],
        }
        
        observations = self._get_observations()
        
        return observations, rewards, done, info
    
    def get_state_description(self) -> Dict:
        """
        Get a structured description of the current state.
        Used for language analysis — maps states to semantic vectors.
        """
        return {
            "target_color": self.target_color,
            "target_name": COLOR_NAMES[self.target_color],
            "collected": {COLOR_NAMES[i]: self.collected[i] for i in range(self.num_objects)},
            "agent_rooms": [self._get_room(a.x, a.y) for a in self.agents],
            "agent_positions": [(a.x, a.y) for a in self.agents],
            "object_positions": [(o.color, o.x, o.y) for o in self.objects],
        }
    
    def _get_room(self, x: int, y: int) -> int:
        """Get room index (0-3) for a position."""
        mid = self.grid_size // 2
        if y < mid:
            return 0 if x < mid else 1
        else:
            return 2 if x < mid else 3


class StructuredGridWorld(GridWorld):
    """
    Extended version with more structured object placement
    for generating meaningful training distributions.
    """
    
    def generate_structured_placement(self) -> List[Tuple[int, int, Tuple[int, int]]]:
        """
        Generate a structured object placement where:
        - Objects are always in specific rooms (learnable pattern)
        - This creates a semantic structure for language to encode
        
        Returns: list of (room_idx, color, (row, col))
        """
        placement = []
        mid = self.grid_size // 2
        room_coords = self._room_positions()
        
        # Structured: each color has a "home room"
        color_home_rooms = {
            0: 0,  # red → NW
            1: 1,  # blue → NE
            2: 2,  # green → SW
            3: 3,  # yellow → SE
        }
        
        for color in range(self.num_objects):
            room_idx = color_home_rooms[color]
            r_start, r_end, c_start, c_end = room_coords[room_idx]
            r = self.rng.randint(r_start + 1, r_end)
            c = self.rng.randint(c_start + 1, c_end)
            placement.append((room_idx, color, (r, c)))
        
        return placement
