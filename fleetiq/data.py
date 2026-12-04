"""Demo dataset: 200 fleet text records and 8 technical-manual passages.

The records are synthetic but realistic. They are generated from a fixed random seed,
so every deployment shows exactly the same data. In production this module would be
replaced by a database query; nothing else needs to change.
"""
from __future__ import annotations

import random
from datetime import date, timedelta

CITIES = ("Bengaluru", "Chennai", "Hyderabad", "Mumbai", "Pune", "Delhi")
CARGO_TYPES = ("Industrial raw materials", "Automobile components", "Pharmaceutical products",
               "Consumer goods", "E-commerce deliveries")
_PLATE_PREFIX = {"Bengaluru": "KA-01", "Chennai": "TN-09", "Hyderabad": "TS-07",
                 "Mumbai": "MH-01", "Pune": "MH-12", "Delhi": "DL-03"}
_PLATE_LETTERS = "ABCDEFGHJKLMNPRSTUVWXYZ"
_SEED = 4150
_RECORD_COUNT = 200
_VEHICLE_COUNT = 42

# (source, template) pairs per underlying fault: one fault, many wordings.
_TEMPLATES = {
    "overheat": [
        ("Driver complaint", "Engine temperature is very high near {km} km mark, vehicle {veh}."),
        ("Driver complaint", "Motor is getting heated again on the highway. {veh}"),
        ("Driver complaint", "Vehicle is overheating in traffic, please check. {veh}"),
        ("Driver complaint", "Temperature indicator has crossed the red mark, parked on the side. Truck {veh}"),
        ("Driver complaint", "Coolant is boiling, steam coming from the bonnet. {veh}"),
        ("Driver complaint", "Engine becomes hot after travelling 50 km. {veh}"),
        ("Vehicle alert", "ALERT {veh}: Engine temperature exceeds threshold ({temp}°C)."),
        ("Technician report", "Inspected {veh}: thermostat stuck closed causing overheating, temp reached {temp}°C."),
        ("Maintenance record", "{veh}: Radiator replaced and coolant flushed after repeated overheating."),
        ("Service-centre note", "{veh}: Radiator fan motor not working, engine running hot. Fan motor replaced."),
    ],
    "coolant_leak": [
        ("Technician report", "Coolant leakage observed near radiator hose on {veh}."),
        ("Driver complaint", "Green water dripping under the engine of {veh}, level going down daily."),
        ("Service-centre note", "Radiator hose cracked on {veh}, coolant level low. Hose replaced."),
    ],
    "battery": [
        ("Service-centre note", "Battery voltage is below normal ({volt}V) on {veh}."),
        ("Driver complaint", "Truck not starting in the morning, self is very weak. {veh}"),
        ("Vehicle alert", "ALERT {veh}: Battery voltage dropped to {volt}V."),
        ("Maintenance record", "{veh}: Battery replaced and terminals cleaned."),
    ],
    "alternator": [
        ("Technician report", "Alternator belt loose on {veh}, battery not charging."),
        ("Driver complaint", "Battery light glowing on dashboard while driving {veh}."),
        ("Maintenance record", "{veh}: Alternator repaired and belt tensioned."),
    ],
    "brake": [
        ("Driver complaint", "Brakes are not working properly, pedal feels spongy. {veh}"),
        ("Driver complaint", "Loud squealing noise when applying brake. {veh}"),
        ("Technician report", "Brake pads worn out below limit on {veh}."),
        ("Maintenance record", "{veh}: Brake pads replaced and brake fluid topped up."),
        ("Vehicle alert", "ALERT {veh}: Low brake air pressure detected."),
    ],
    "tyre": [
        ("Driver complaint", "Front tyre punctured near toll plaza, {veh} waiting for help."),
        ("Accident report", "Roadside assistance: rear tyre burst on {veh}, {km} km from depot."),
        ("Maintenance record", "{veh}: Two rear tyres replaced, wheel alignment done."),
    ],
    "transmission": [
        ("Driver complaint", "Gear is slipping while climbing the flyover. {veh}"),
        ("Driver complaint", "Clutch is very hard and gear not engaging. {veh}"),
        ("Technician report", "Clutch plate worn out on {veh}."),
        ("Maintenance record", "{veh}: Clutch plate replaced and gearbox oil changed."),
    ],
    "fuel": [
        ("Driver complaint", "Mileage dropped suddenly, diesel smell in the cabin. {veh}"),
        ("Technician report", "Fuel injector clogged on {veh}, black smoke from exhaust."),
        ("Vehicle alert", "ALERT {veh}: Fuel level dropped abnormally, possible fuel leak."),
    ],
    "stall": [
        ("Accident report", "Vehicle stopped suddenly on the highway, engine died. {veh}"),
        ("Driver complaint", "Engine switched off on its own and will not start. {veh}"),
        ("Accident report", "Roadside assistance requested: {veh} broken down near {city} ring road."),
    ],
    "accident": [
        ("Accident report", "{veh} collided with a two-wheeler at a signal, minor damage to bumper."),
        ("Accident report", "{veh} hit the divider while avoiding a cow, front bumper damaged."),
        ("Accident report", "Rear-end collision involving {veh}; no injuries reported."),
    ],
    "delay": [
        ("Customer complaint", "Delivery delayed due to vehicle breakdown. Consignment of {cargo} on {veh}."),
        ("Customer complaint", "Our {cargo} shipment arrived 6 hours late, driver said the truck had a problem. {veh}"),
        ("Customer complaint", "Consignment still not delivered, {veh} stuck in {city} for a day."),
    ],
}

# How often each fault appears in the generated data (overheating is the most common).
_FAULT_FREQUENCY = {"overheat": 30, "coolant_leak": 10, "battery": 14, "alternator": 8, "brake": 16, "tyre": 12,
                    "transmission": 10, "fuel": 9, "stall": 10, "accident": 8, "delay": 13}


def _generate_records() -> list[dict]:
    rng = random.Random(_SEED)

    vehicles = []
    for i in range(_VEHICLE_COUNT):
        city = CITIES[i % len(CITIES)]
        plate = f"{_PLATE_PREFIX[city]}-{rng.choice(_PLATE_LETTERS)}{rng.choice(_PLATE_LETTERS)}-{rng.randint(1000, 9998)}"
        vehicles.append({"plate": plate, "city": city, "cargo": CARGO_TYPES[i % len(CARGO_TYPES)]})
    problem_vehicles = vehicles[:6]  # these break down more often, giving realistic repeat failures

    fault_pool = [fault for fault, weight in _FAULT_FREQUENCY.items() for _ in range(weight)]
    start = date(2026, 10, 1)
    records = []
    for i in range(_RECORD_COUNT):
        fault = rng.choice(fault_pool)
        if (fault == "overheat" and rng.random() < 0.5) or rng.random() < 0.25:
            vehicle = rng.choice(problem_vehicles)
        else:
            vehicle = rng.choice(vehicles)
        source, template = rng.choice(_TEMPLATES[fault])
        text = template.format(
            veh=vehicle["plate"], city=vehicle["city"], cargo=vehicle["cargo"].lower(),
            km=rng.randint(20, 199), temp=rng.randint(104, 121), volt=f"{10.6 + rng.random() * 1.2:.1f}",
        )
        records.append({
            "id": f"REC-{i + 1:04d}",
            "date": (start + timedelta(days=rng.randint(1, 60))).isoformat(),
            "source": source, "city": vehicle["city"], "vehicleId": vehicle["plate"],
            "cargo": vehicle["cargo"], "text": text,
            "label": fault,  # ground-truth fault (known because we generated the text); used to train/evaluate models
        })
    return sorted(records, key=lambda r: r["date"])


RECORDS: list[dict] = _generate_records()
SOURCES = tuple(sorted({r["source"] for r in RECORDS}))

MANUALS: list[dict] = [
    {"id": "MAN-01", "title": "Procedure for radiator inspection",
     "tags": "radiator coolant cooling overheating leak hose",
     "text": "1) Park on level ground and let the engine cool for 30 minutes. 2) Check coolant level in the expansion tank. "
             "3) Inspect radiator core and hoses for cracks, green residue or leakage. 4) Pressure-test the cap at 0.9-1.1 bar. "
             "5) Check radiator fan operation at 95°C. 6) Replace damaged hoses and flush coolant every 40,000 km."},
    {"id": "MAN-02", "title": "Engine overheating troubleshooting",
     "tags": "overheating temperature hot heated thermostat fan coolant boiling red mark",
     "text": "If the temperature gauge enters the red zone: stop safely, idle 1 minute, then switch off. Do not open the radiator "
             "cap when hot. Probable causes in order: low coolant / leakage, stuck thermostat, faulty radiator fan, clogged "
             "radiator, water pump failure. Repeated overheating within 30 days requires radiator and thermostat replacement."},
    {"id": "MAN-03", "title": "Battery and charging system test",
     "tags": "battery voltage alternator charging starting self weak light",
     "text": "A healthy battery reads 12.4-12.7V at rest and 13.8-14.4V with the engine running. Below 12.0V at rest: recharge or "
             "replace. If running voltage is under 13.5V, inspect alternator belt tension and alternator output. Clean corroded "
             "terminals with baking soda solution."},
    {"id": "MAN-04", "title": "Brake system inspection",
     "tags": "brake pads spongy pedal air pressure squeal noise fluid",
     "text": "Take the vehicle off the road immediately on brake complaints. Check air pressure (min 6.5 bar), brake fluid level, "
             "pad thickness (replace below 3 mm), and bleed lines if the pedal is spongy. Squealing indicates worn pads or glazed drums."},
    {"id": "MAN-05", "title": "Roadside tyre change and puncture SOP",
     "tags": "tyre tire puncture burst flat wheel roadside",
     "text": "Switch on hazard lights and place a warning triangle 50 m behind. Loosen wheel nuts before jacking. Fit the spare, "
             "torque nuts to 450 Nm in a star pattern and recheck after 50 km. Report burst tyres for alignment inspection."},
    {"id": "MAN-06", "title": "Clutch and gearbox adjustment",
     "tags": "clutch gear gearbox slipping engaging transmission hard",
     "text": "Gear slipping under load usually indicates a worn clutch plate. Hard clutch: check hydraulic fluid and release "
             "bearing. Adjust free play to 15-25 mm. Change gearbox oil every 60,000 km."},
    {"id": "MAN-07", "title": "Fuel system diagnostics",
     "tags": "fuel diesel injector leak mileage smoke smell",
     "text": "Diesel smell or sudden mileage drop: inspect fuel lines and tank for leaks first. Black smoke indicates clogged "
             "injectors or air filter. Bleed the fuel system after filter replacement."},
    {"id": "MAN-08", "title": "Accident and breakdown reporting SOP",
     "tags": "accident collision breakdown stopped roadside hit crash",
     "text": "Ensure driver and public safety first. Photograph the scene, record vehicle number, location and time, and inform "
             "the control room within 15 minutes. For breakdowns, the control room dispatches the nearest service partner and "
             "notifies affected customers."},
]


# Held-out evaluation set: NEW phrasings written independently of the templates above,
# so models are tested on wording they have never seen (like real drivers).
EVAL_SET: list[tuple[str, str]] = [
    ("The needle on the temperature gauge is in the red zone", "overheat"),
    ("Steam is coming out of the bonnet and the engine feels very hot", "overheat"),
    ("Engine heating up badly after climbing the ghat section", "overheat"),
    ("Radiator fan is not spinning and the engine is running hot", "overheat"),
    ("There is a puddle of green liquid under the truck every morning", "coolant_leak"),
    ("Coolant reservoir keeps emptying, hose looks wet", "coolant_leak"),
    ("Radiator hose has a crack and is dripping", "coolant_leak"),
    ("Coolant leaking from the bottom of the radiator", "coolant_leak"),
    ("Truck would not crank this morning, battery seems dead", "battery"),
    ("Self motor is weak and the vehicle takes long to start", "battery"),
    ("Battery reading only 11 volts at rest", "battery"),
    ("Had to jump start the vehicle twice this week", "battery"),
    ("Charging warning light is on while driving", "alternator"),
    ("Alternator making whining noise and battery is draining", "alternator"),
    ("Battery not getting charged even after a long drive", "alternator"),
    ("Fan belt is loose and the charging indicator glows", "alternator"),
    ("Pedal goes all the way to the floor when I brake", "brake"),
    ("Grinding sound from the front wheels while stopping", "brake"),
    ("Braking distance has increased a lot, feels unsafe", "brake"),
    ("Air pressure warning for brakes keeps coming on", "brake"),
    ("Rear left tyre went flat on the expressway", "tyre"),
    ("Tyre exploded near the toll gate", "tyre"),
    ("Tread on the front tires is completely worn", "tyre"),
    ("Got a puncture, need a spare wheel urgently", "tyre"),
    ("Gears are grinding and hard to shift into third", "transmission"),
    ("Clutch pedal is very stiff", "transmission"),
    ("Vehicle jumps out of gear on slopes", "transmission"),
    ("Gearbox making a loud noise when changing gears", "transmission"),
    ("Strong smell of diesel near the fuel tank", "fuel"),
    ("Fuel consumption has gone up suddenly", "fuel"),
    ("Thick black smoke from the exhaust when accelerating", "fuel"),
    ("Fuel is dripping from the tank", "fuel"),
    ("Engine cut off in the middle of the road and would not restart", "stall"),
    ("Truck broke down on the highway", "stall"),
    ("Vehicle suddenly stopped and is not starting again", "stall"),
    ("Engine dies whenever it idles at signals", "stall"),
    ("Our truck rammed into a car at the junction", "accident"),
    ("Minor collision with an auto rickshaw, headlight broken", "accident"),
    ("Vehicle skidded and hit the barrier", "accident"),
    ("Bus hit our truck from behind at the signal", "accident"),
    ("Customer says the consignment has not arrived yet", "delay"),
    ("Parcel delivery is two days late", "delay"),
    ("Medicines were delivered much later than promised", "delay"),
    ("Order still pending, shipment stuck at the depot", "delay"),
]
