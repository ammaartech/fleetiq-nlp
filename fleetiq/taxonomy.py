"""The fleet fault catalogue and other domain vocabulary.

This is the file to edit when the business adds a new fault type or a new way that
drivers describe an existing one: no other code needs to change.

Each fault has:
  * phrases: multi-word expressions; a match is strong evidence (weight 3)
  * words:   single keywords, matched after stemming (weight 1)
  * severity: 0 Info, 1 Low, 2 Medium, 3 High, 4 Critical
"""
from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Fault:
    key: str
    name: str
    category: str
    severity: int
    phrases: tuple[str, ...]
    words: tuple[str, ...]


FAULTS: dict[str, Fault] = {f.key: f for f in [
    Fault("overheat", "Engine Overheating", "Cooling System", 3,
          ("overheat", "temperature is very high", "temperature high", "getting heated", "running hot",
           "becomes hot", "engine hot", "red mark", "coolant is boiling", "coolant boiling", "steam",
           "temperature exceeds", "temp reached", "thermostat", "radiator fan", "heating up", "heated"),
          ("overheat", "overheating", "heat", "heated", "hot", "temperature", "temp", "boil", "boiling",
           "thermostat", "steam", "radiator")),
    Fault("coolant_leak", "Coolant Leakage", "Cooling System", 2,
          ("coolant leak", "coolant leakage", "radiator hose", "green water", "dripping under",
           "coolant level low", "hose cracked"),
          ("coolant", "leak", "leakage", "dripping", "hose", "radiator")),
    Fault("battery", "Low Battery Voltage", "Electrical", 2,
          ("battery voltage", "below normal", "not starting", "self is", "self weak", "dead battery",
           "battery replaced", "battery weak", "voltage dropped"),
          ("battery", "voltage", "volt", "starting", "self", "cranking", "terminal", "terminals")),
    Fault("alternator", "Alternator / Charging Fault", "Electrical", 2,
          ("alternator", "not charging", "battery light", "charging light", "belt loose"),
          ("alternator", "charging", "belt")),
    Fault("brake", "Brake System Failure", "Brakes", 4,
          ("brake", "brakes are not working", "spongy", "brake pads", "air pressure", "squealing"),
          ("brake", "brakes", "braking", "pads", "spongy", "squeal", "squealing", "pedal")),
    Fault("tyre", "Tyre Puncture / Burst", "Tyres", 3,
          ("puncture", "tyre burst", "tire burst", "flat tyre", "flat tire", "tyres replaced", "wheel alignment"),
          ("tyre", "tyres", "tire", "tires", "puncture", "punctured", "burst", "flat", "wheel")),
    Fault("transmission", "Clutch / Gearbox Fault", "Transmission", 2,
          ("gear is slipping", "gear slipping", "clutch", "not engaging", "gearbox"),
          ("gear", "gearbox", "clutch", "slipping", "engaging", "transmission")),
    Fault("fuel", "Fuel System Issue", "Fuel System", 2,
          ("fuel leak", "mileage dropped", "diesel smell", "injector", "black smoke", "fuel level dropped"),
          ("fuel", "diesel", "petrol", "injector", "mileage", "smoke", "exhaust")),
    Fault("stall", "Engine Stall / Breakdown", "Engine", 3,
          ("stopped suddenly", "engine died", "switched off on its own", "will not start", "won't start",
           "broken down", "breakdown", "stalled"),
          ("stall", "stalled", "died", "breakdown", "broken", "stopped")),
    Fault("accident", "Collision / Accident", "Safety", 4,
          ("collided", "collision", "hit the", "accident", "crash", "rammed", "bumper damaged", "injur"),
          ("accident", "collision", "collided", "crash", "hit", "bumper", "injury", "injuries", "damage", "damaged")),
    Fault("delay", "Delivery Delay", "Customer Impact", 2,
          ("delivery delayed", "arrived", "late", "not delivered", "shipment", "consignment", "delayed"),
          ("delay", "delayed", "late", "delivery", "shipment", "consignment", "customer")),
]}

SEVERITY_LABELS = ("Info", "Low", "Medium", "High", "Critical")

SEVERITY_ACTIONS = {
    4: "Stop vehicle immediately; dispatch roadside team and alert the control room",
    3: "Schedule same-day inspection at the nearest service centre",
    2: "Add to next scheduled maintenance (within 72 hours)",
    1: "Log for monitoring",
    0: "No action needed",
}

# Words that mean different things in different contexts. For each sense we list
# context words that point to it. A word with no senses is simply flagged as vague.
AMBIGUOUS_TERMS: dict[str, dict[str, tuple[str, ...]]] = {
    "hot": {
        "engine temperature (fault)": ("engine", "motor", "temperature", "coolant", "travelling", "running", "bonnet", "gauge"),
        "ambient weather (not a fault)": ("weather", "outside", "afternoon", "summer", "sun", "day"),
        "cargo temperature / cold-chain": ("cargo", "pharma", "medicine", "container", "reefer", "cold"),
    },
    "heated": {
        "engine temperature (fault)": ("engine", "motor", "highway", "temperature"),
        "argument / driver behaviour": ("argument", "customer", "driver", "police"),
    },
    "stopped": {
        "breakdown (fault)": ("suddenly", "died", "engine", "highway", "won", "start"),
        "planned / traffic stop (not a fault)": ("signal", "checkpost", "toll", "police", "traffic", "rest", "lunch"),
    },
    "noise": {
        "brake noise": ("brake", "braking", "pedal"),
        "engine noise": ("engine", "motor", "knocking"),
        "suspension noise": ("bump", "suspension", "speed breaker", "pothole"),
    },
    "leak": {
        "coolant leak": ("coolant", "radiator", "green", "hose"),
        "fuel leak": ("fuel", "diesel", "petrol", "smell"),
        "oil leak": ("oil", "black", "engine oil"),
    },
    "leakage": {
        "coolant leak": ("coolant", "radiator", "green", "hose"),
        "fuel leak": ("fuel", "diesel"),
        "oil leak": ("oil",),
    },
    "light": {
        "dashboard warning light": ("dashboard", "warning", "battery", "glowing", "indicator", "check"),
        "headlight / tail-light": ("headlight", "tail", "night", "lamp"),
    },
    "smoke": {
        "exhaust smoke (fuel/engine)": ("exhaust", "black", "white", "silencer"),
        "smoke from bonnet (overheating/fire)": ("bonnet", "engine bay", "steam", "burning"),
    },
    "problem": {},
    "issue": {},
}

# Known city names, including older or alternative spellings.
CITY_ALIASES = {
    "bengaluru": "Bengaluru", "bangalore": "Bengaluru",
    "chennai": "Chennai", "madras": "Chennai",
    "hyderabad": "Hyderabad",
    "mumbai": "Mumbai", "bombay": "Mumbai",
    "pune": "Pune",
    "delhi": "Delhi", "new delhi": "Delhi",
}

COMPONENTS = (
    "radiator", "radiator hose", "radiator fan", "coolant", "thermostat", "water pump", "engine", "motor",
    "battery", "alternator", "belt", "terminals", "brake pads", "brake", "brake fluid", "tyre", "tire",
    "wheel", "clutch plate", "clutch", "gearbox", "gear", "fuel injector", "injector", "fuel", "exhaust",
    "bumper", "bonnet", "dashboard", "temperature indicator",
)

REPAIR_ACTIONS = (
    "replaced", "repaired", "flushed", "cleaned", "tensioned", "topped up", "inspected", "changed", "alignment done",
)
