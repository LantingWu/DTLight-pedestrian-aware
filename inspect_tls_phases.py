import os
import sys
from pathlib import Path

sys.path.insert(0, "src")

from configs.map_config import map_configs
from sumolib.net import readNet

map_name = "2lane"
net_path = Path(map_configs[map_name]["net"])

if not net_path.is_absolute():
    net_path = Path(".") / net_path

net = readNet(str(net_path), withPrograms=True)

print("NET:", net_path)

for tls in net.getTrafficLights():
    print("=" * 80)
    print("TLS ID:", tls.getID())

    programs = tls.getPrograms()

    for program_id, program in programs.items():
        print("Program:", program_id)

        phases = program.getPhases()

        for i, phase in enumerate(phases):
            print(f"Phase {i}: duration={phase.duration}, state={phase.state}")