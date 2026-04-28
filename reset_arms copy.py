from lerobot.robots.so_follower import SO100Follower, SO100FollowerConfleig  
from lerobot.teleoperators.so_leader import SO100Leader, SO100LeaderConfig  
# 101 config
from lerobot.robots.so_follower import SO101Follower, SO101FollowerConfleig  
from lerobot.teleoperators.so_leader import SO101Leader, SO101LeaderConfig  

  
# Configure follower arm  
follower_config = SO101FollowerConfleig(  
    port="/dev/ttyfollow0",  
    id="my_awesome_follower_arm0"  
)  
  
# Configure leader arm  
# leader_config = SO100LeaderConfig(  
#     port="/dev/ttyfollow0",  
#     id="my_awesome_leader_arm"  
# )  
  
# Create instances  
follower = SO100Follower(follower_config)  
# leader = SO100Leader(leader_config)  
  
# Connect both devices  
follower.connect()  
# leader.connect()  
  
# Enable torque on both arms  
follower.bus.enable_torque()  
# leader.bus.enable_torque()  
  
# Disconnect when done  
follower.disconnect()  
# leader.disconnect()