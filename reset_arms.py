from lerobot.robots.so_follower import SO101Follower, SO101FollowerConfig  
from lerobot.teleoperators.so_leader import SO101Leader, SO101LeaderConfig  
  
# Configure follower arm  
follower_config = SO101FollowerConfig(  
    port="/dev/ttyfollow0",  
    id="my_awesome_follower_arm0"  
)  
  
# Configure leader arm  
leader_config = SO101LeaderConfig(  
    port="/dev/ttyleader0",  # Note: Use leader port, not follower port  
    id="my_awesome_leader_arm0"  
)  
  
# Create instances  
follower = SO101Follower(follower_config)  
leader = SO101Leader(leader_config)  
  
# Connect both devices  
follower.connect()  
leader.connect()  
  
# Enable torque on both arms  
follower.bus.enable_torque()  
leader.bus.enable_torque()  
  
# Disconnect when done  
follower.disconnect()  
leader.disconnect()