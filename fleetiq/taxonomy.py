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

# Words that mean different things in different contexts (used for word-sense disambiguation).
# Each sense has a gloss (a dictionary-style definition with an example) and cue words.
# Simplified Lesk compares the message with gloss + cues; BERT compares meaning with the gloss.
# is_fault=False marks senses that are NOT a vehicle problem (e.g. hot weather).
@dataclass(frozen=True)
class Sense:
    name: str
    gloss: str
    cues: tuple[str, ...]
    is_fault: bool = True


AMBIGUOUS_TERMS: dict[str, tuple[Sense, ...]] = {
    "hot": (
        Sense("engine temperature (fault)", "The engine or motor is running hot; the temperature gauge is high and the coolant may boil.",
              ("engine", "motor", "temperature", "coolant", "travelling", "running", "bonnet", "gauge", "radiator")),
        Sense("ambient weather (not a fault)", "The weather outside is hot; a sunny summer day with high air temperature.",
              ("weather", "outside", "afternoon", "summer", "sun", "day", "today", "climate"), is_fault=False),
        Sense("cargo temperature / cold-chain", "The cargo or container is warm; medicines in the reefer are above the cold-chain limit.",
              ("cargo", "pharma", "medicine", "container", "reefer", "cold", "consignment")),
    ),
    "heated": (
        Sense("engine temperature (fault)", "The engine got heated and is overheating while driving on the highway.",
              ("engine", "motor", "highway", "temperature", "coolant")),
        Sense("argument / driver behaviour (not a fault)", "A heated argument or angry exchange between the driver and a customer or police.",
              ("argument", "customer", "police", "angry", "fight", "shouting"), is_fault=False),
    ),
    "stopped": (
        Sense("breakdown (fault)", "The vehicle stopped suddenly because the engine died and it will not start again.",
              ("suddenly", "died", "engine", "start", "breakdown", "dead")),
        Sense("planned / traffic stop (not a fault)", "The truck stopped at a toll plaza, signal, checkpost or for a planned rest break.",
              ("signal", "checkpost", "toll", "police", "traffic", "rest", "lunch", "plaza", "break"), is_fault=False),
    ),
    "noise": (
        Sense("brake noise", "Squealing or grinding noise from the brakes when the pedal is pressed.", ("brake", "braking", "pedal", "stopping")),
        Sense("engine noise", "Knocking or rattling noise from the engine or motor.", ("engine", "motor", "knocking", "rattling")),
        Sense("suspension noise", "Clunking noise from the suspension over bumps and potholes.", ("bump", "suspension", "pothole", "speed breaker")),
    ),
    "leak": (
        Sense("coolant leak", "Green coolant leaking from the radiator or hose.", ("coolant", "radiator", "green", "hose")),
        Sense("fuel leak", "Diesel or petrol leaking from the fuel tank or lines, with a fuel smell.", ("fuel", "diesel", "petrol", "smell", "tank")),
        Sense("oil leak", "Black engine oil leaking from the sump or gasket.", ("oil", "black", "sump", "gasket")),
    ),
    "light": (
        Sense("dashboard warning light", "A warning light or indicator glowing on the dashboard.", ("dashboard", "warning", "battery", "glowing", "indicator", "check")),
        Sense("headlight / tail-light", "The headlight, tail-light or lamp is not working at night.", ("headlight", "tail", "night", "lamp", "bulb")),
    ),
    "smoke": (
        Sense("exhaust smoke (fuel/engine)", "Black or white smoke coming from the exhaust or silencer.", ("exhaust", "black", "white", "silencer")),
        Sense("smoke from bonnet (overheating/fire)", "Smoke or steam coming from under the bonnet or engine bay, possible fire.", ("bonnet", "engine bay", "steam", "burning", "fire")),
    ),
    "problem": (),
    "issue": (),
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
