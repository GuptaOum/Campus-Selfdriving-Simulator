# Campus Self-Driving Simulator

A simulated copy of the **Dr. Ambedkar Institute of Technology for Divyangjan (AITD), Kanpur** campus, built in
[Webots](https://cyberbotics.com/) R2025a. An autonomous 1/3-scale car drives it on its own: it keeps to the
left lane, gives way to pedestrians and cyclists, curves around parked cars, slows for the speed breaker and parks
itself in the grey open area.

The aim is to test the driving software in simulation before building the real campus bot.

![Campus overview](docs/screenshots/01_campus_overview.png)

## Demo

- **Full mission:** from outside the Main Gate to the Canteen, H-Block, Chemical Block, Faculty houses, Girls
  Hostel and the AITD portico, then park in slot R1. It takes **285 s, about 1.3 km**, with no help.
- Video (4x fast-forward): [`campus_bot_mission_small.mp4`](campus_bot_mission_small.mp4)

| | |
|---|---|
| ![Main Gate](docs/screenshots/03_main_gate.png) | ![The bot](docs/screenshots/04_bot_closeup.png) |
| Start: outside the Main Gate | The bot: camera mast 2 ft above the body, GPS on the roof |
| ![Passing a parked car](docs/screenshots/05_passing_parked_car.png) | ![Gate 2](docs/screenshots/06_gate2_junction.png) |
| Curving around a parked car | Gate 2 junction: a walker and a cyclist cross here |
| ![Portico](docs/screenshots/07_aitd_portico.png) | ![Parking](docs/screenshots/08_grey_open_area_parking.png) |
| Main entrance (AITD portico) | Grey open area and parking slots |
| ![Canteen](docs/screenshots/09_canteen.png) | ![H-Block](docs/screenshots/10_h_block_chemical_block.png) |
| Canteen | H-Block and Chemical Block road |
| ![Faculty houses](docs/screenshots/11_faculty_houses.png) | ![Girls hostel](docs/screenshots/12_girls_hostel.png) |
| Faculty houses | Girls Hostel |
| ![Main road](docs/screenshots/13_main_road_aerial.png) | ![Driver view](docs/screenshots/16_driver_view_gate2.png) |
| Main road from above | Driver's-eye view approaching Gate 2 |
| ![Campus core](docs/screenshots/02_campus_core.png) | ![Rounded corner](docs/screenshots/17_rounded_corner.png) |
| Campus core | Rounded 90-degree corner |
| ![Top ring](docs/screenshots/14_top_ring_hostels.png) | ![Bottom ring](docs/screenshots/15_bottom_ring_open_area.png) |
| Top ring road by the hostels | Bottom ring road and the open area |

## The bot

| | |
|---|---|
| Size | 1/3 of a car: 1.40 x 0.58 m, wheelbase 0.87 m |
| Steering | Ackermann front steering, rear-wheel drive |
| Speed | 20 km/h on straights, up to 15 km/h in turns, never below 5 km/h unless stopping |

### Sensors

| Sensor | Used for |
|---|---|
| RGB camera, 0.61 m (2 ft) above the body | lane markings, speed breaker, drivable-area segmentation |
| Front depth camera | distance to every object ahead (1.4 to 14 m) |
| 2 side depth cameras (60 deg left and right) | people and cyclists coming in from the sides |
| 6 ultrasonic sensors | emergency stop for anything within 1 m in front |
| GPS, IMU, wheel encoders | position and heading |

### Sensor fusion

```
 GPS ---------------------------\
 wheel encoders + IMU heading ---> POSE <-- lane markings seen by the camera (checked on the ground by depth)
                                     |
 RGB camera --> drivable-area segmentation ----\
 RGB camera --> speed breaker -----------------\
 3 depth cameras (levelled by IMU) -------------> objects --> tracker (static / approaching / crossing / receding)
                                                                 |
                 ROUTE (road-graph planner) ---> SPEED + STEERING <--- ultrasonic ring (overrides everything)
```

- **Where am I?** Wheel encoders and the IMU track movement continuously. GPS slowly corrects their drift, and the
  lane lines the camera sees correct the side-to-side position.
- **What is around me?** The three depth cameras give 3-D points. These are levelled by the IMU and grouped into
  objects: car, cyclist, pedestrian or other.
- **What will it do?** A tracker estimates each object's velocity and predicts whether it will be on the route
  when the bot gets there.
- **Decision:**
  - **Crossing:** slow down.
  - **Approaching:** slow down.
  - **On the path:** stop.
  - **Standing still or parked:** curve around it, after checking the other lane is clear.
  - **Within 1 m in front:** the ultrasonic emergency stop overrides everything.

The full write-up is in [REPORT.md](REPORT.md).

## Traffic in the world

- 16 pedestrians walking fixed routes clear of cars and buildings, and 10 standing.
- 5 cyclists that stay on the roads (one rides head-on at the bot, one darts across Gate 2).
- 8 cars parked in the lanes on both sides of the road, 13 in the parking areas, and a barricade closing one lane.

The pedestrians and cyclists do **not** give way to the bot, so the bot has to give way to them.

## Run it

Requirements: Webots R2025a, Python 3 with `numpy`, plus `matplotlib` for the GPS goal picker.

```powershell
python build_campus.py                                  # (re)generate worlds/campus.wbt
webots --mode=realtime worlds/campus.wbt                # open the simulation
python bot_cmd_gui.py                                   # command box on top of the Webots window
```

### Commands

Type these into the command box:

```
goto canteen hold 10        drive to the canteen and wait 10 s
goto 40 176 hold 5          drive to a GPS point (metres), snapped to the nearest road
park R1                     park in slot R1 / R2 / L1 in the grey open area
```

Places: `canteen`, `h_block`, `chemical_block`, `faculty_houses`, `girls_hostel`, `main_portico`.

- **Preset mission:** to run the full mission, copy `controllers/campus_drive/mission_full.json` over
  `mission.json`.
- **Pick goals on the map:** `python pick_gps_goals.py` lets you click GPS goals on the campus map.

## Files

```
build_campus.py              generates the whole world (roads, buildings, traffic, bot, sensors)
worlds/campus.wbt            the generated Webots world
controllers/campus_drive/    the self-driving controller
    campus_drive.py          main loop, sensor fusion, decisions, mission and command mode
    planner.py               road-graph route planning, lanes, rounded corners, gates, speed limits
    vision.py                segmentation, lane points, speed breaker, 3-D obstacle points
    tracker.py               object tracking and motion classes
    campus_map.py            road graph, destinations, parking slots
controllers/cyclist/         cyclist NPCs (stay on roads, ride around parked cars)
controllers/pedestrian/      pedestrian NPCs (walk around parked cars)
controllers/campus_shots/    takes the screenshots in docs/screenshots
bot_cmd_gui.py, bot_cmd.py   live command box / terminal
pick_gps_goals.py            click GPS goals on the campus map
inputs/                      campus sketch, logo and name artwork used to build the world
REPORT.md                    project report
```

## Limitations and next steps

- Object classes come from the size and height of depth clusters. A trained detector such as YOLO on the RGB
  camera would give proper labels.
- The map scale (0.25 m per sketch pixel) is an estimate. One measured campus distance would fix it.
- The same structure ports to ROS 2 on the real robot: sensor topics in, Ackermann command out.

## Credits

The pedestrian controller is adapted from the Webots sample walker (Copyright Cyberbotics Ltd., Apache License 2.0).
