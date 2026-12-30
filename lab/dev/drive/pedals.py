"""Which keys drive() makes of differently worded briefs."""
import sys
from pathlib import Path
R = Path(__file__).resolve().parents[3]; sys.path[:0] = [str(R / "harness"), str(R / "lab")]
from brief import Brief; from drive import pedals
for d,c in [("Drive as far as you can.","Up arrow accelerates, down brakes, left and right steer."),("Race three laps.","W to accelerate, S to brake, A and D to steer. Press Enter to start."),("Drive the car.","X accelerates, Z brakes, left and right arrows steer."),("Avoid the other cars on the road.","Left and right arrows change lanes."),("Drive.","Hold Space for gas. Arrow keys steer."),("Race.","Arrow keys or WASD to drive."),("Race against the clock.","Use the arrow keys to drive: up to accelerate, down to brake, left and right to steer. Press Space to start."),("Drive.","A steers left and D steers right. Hold W for gas."),("Drive.","Arrow keys steer, accelerate and brake. Shift is nitro."),("Drive.","Click to start. WASD to drive."),("Race.","Press Z to accelerate, X to brake, arrow left/right to turn."),("Drive a car.","Move the mouse to steer. Hold the left button to accelerate."),("Race","Q and D steer, Z accelerates, S brakes.")]:
    b=Brief(d,c); print(b.kind,pedals(b),b.start,"|",c)
