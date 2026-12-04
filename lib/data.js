// Synthetic but realistic dataset for TransLogix Fleet Services.
// Deterministic (seeded) so search results and the dashboard stay the same on every deploy.

export const CITIES = ['Bengaluru', 'Chennai', 'Hyderabad', 'Mumbai', 'Pune', 'Delhi'];
const PLATE = { Bengaluru: 'KA-01', Chennai: 'TN-09', Hyderabad: 'TS-07', Mumbai: 'MH-01', Pune: 'MH-12', Delhi: 'DL-03' };
export const CARGO = ['Industrial raw materials', 'Automobile components', 'Pharmaceutical products', 'Consumer goods', 'E-commerce deliveries'];
export const SOURCES = ['Driver complaint', 'Technician report', 'Maintenance record', 'Vehicle alert', 'Accident report', 'Customer complaint', 'Service-centre note'];

function rng(seed) {
  return () => {
    seed |= 0; seed = (seed + 0x6d2b79f5) | 0;
    let t = Math.imul(seed ^ (seed >>> 15), 1 | seed);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}
const rand = rng(4150);
const pick = (a) => a[Math.floor(rand() * a.length)];
const L = 'ABCDEFGHJKLMNPRSTUVWXYZ';

// 42 vehicles, each tied to a home city (plate prefix matches city)
const VEHICLES = Array.from({ length: 42 }, (_, i) => {
  const city = CITIES[i % CITIES.length];
  const plate = `${PLATE[city]}-${pick(L)}${pick(L)}-${String(1000 + Math.floor(rand() * 8999))}`;
  return { plate, city, cargo: CARGO[i % CARGO.length] };
});

// [source, text] templates per underlying fault. Same fault, many different wordings.
const T = {
  overheat: [
    ['Driver complaint', 'Engine temperature is very high near {km} km mark, vehicle {veh}.'],
    ['Driver complaint', 'Motor is getting heated again on the highway. {veh}'],
    ['Driver complaint', 'Vehicle is overheating in traffic, please check. {veh}'],
    ['Driver complaint', 'Temperature indicator has crossed the red mark, parked on the side. Truck {veh}'],
    ['Driver complaint', 'Coolant is boiling, steam coming from the bonnet. {veh}'],
    ['Driver complaint', 'Engine becomes hot after travelling 50 km. {veh}'],
    ['Vehicle alert', 'ALERT {veh}: Engine temperature exceeds threshold ({temp}°C).'],
    ['Technician report', 'Inspected {veh}: thermostat stuck closed causing overheating, temp reached {temp}°C.'],
    ['Maintenance record', '{veh}: Radiator replaced and coolant flushed after repeated overheating.'],
    ['Service-centre note', '{veh}: Radiator fan motor not working, engine running hot. Fan motor replaced.'],
  ],
  coolant_leak: [
    ['Technician report', 'Coolant leakage observed near radiator hose on {veh}.'],
    ['Driver complaint', 'Green water dripping under the engine of {veh}, level going down daily.'],
    ['Service-centre note', 'Radiator hose cracked on {veh}, coolant level low. Hose replaced.'],
  ],
  battery: [
    ['Service-centre note', 'Battery voltage is below normal ({volt}V) on {veh}.'],
    ['Driver complaint', 'Truck not starting in the morning, self is very weak. {veh}'],
    ['Vehicle alert', 'ALERT {veh}: Battery voltage dropped to {volt}V.'],
    ['Maintenance record', '{veh}: Battery replaced and terminals cleaned.'],
  ],
  alternator: [
    ['Technician report', 'Alternator belt loose on {veh}, battery not charging.'],
    ['Driver complaint', 'Battery light glowing on dashboard while driving {veh}.'],
    ['Maintenance record', '{veh}: Alternator repaired and belt tensioned.'],
  ],
  brake: [
    ['Driver complaint', 'Brakes are not working properly, pedal feels spongy. {veh}'],
    ['Driver complaint', 'Loud squealing noise when applying brake. {veh}'],
    ['Technician report', 'Brake pads worn out below limit on {veh}.'],
    ['Maintenance record', '{veh}: Brake pads replaced and brake fluid topped up.'],
    ['Vehicle alert', 'ALERT {veh}: Low brake air pressure detected.'],
  ],
  tyre: [
    ['Driver complaint', 'Front tyre punctured near toll plaza, {veh} waiting for help.'],
    ['Accident report', 'Roadside assistance: rear tyre burst on {veh}, {km} km from depot.'],
    ['Maintenance record', '{veh}: Two rear tyres replaced, wheel alignment done.'],
  ],
  transmission: [
    ['Driver complaint', 'Gear is slipping while climbing the flyover. {veh}'],
    ['Driver complaint', 'Clutch is very hard and gear not engaging. {veh}'],
    ['Technician report', 'Clutch plate worn out on {veh}.'],
    ['Maintenance record', '{veh}: Clutch plate replaced and gearbox oil changed.'],
  ],
  fuel: [
    ['Driver complaint', 'Mileage dropped suddenly, diesel smell in the cabin. {veh}'],
    ['Technician report', 'Fuel injector clogged on {veh}, black smoke from exhaust.'],
    ['Vehicle alert', 'ALERT {veh}: Fuel level dropped abnormally, possible fuel leak.'],
  ],
  stall: [
    ['Accident report', 'Vehicle stopped suddenly on the highway, engine died. {veh}'],
    ['Driver complaint', 'Engine switched off on its own and will not start. {veh}'],
    ['Accident report', 'Roadside assistance requested: {veh} broken down near {city} ring road.'],
  ],
  accident: [
    ['Accident report', '{veh} collided with a two-wheeler at a signal, minor damage to bumper.'],
    ['Accident report', '{veh} hit the divider while avoiding a cow, front bumper damaged.'],
    ['Accident report', 'Rear-end collision involving {veh}; no injuries reported.'],
  ],
  delay: [
    ['Customer complaint', 'Delivery delayed due to vehicle breakdown. Consignment of {cargoL} on {veh}.'],
    ['Customer complaint', 'Our {cargoL} shipment arrived 6 hours late, driver said the truck had a problem. {veh}'],
    ['Customer complaint', 'Consignment still not delivered, {veh} stuck in {city} for a day.'],
  ],
};
const WEIGHT = { overheat: 30, coolant_leak: 10, battery: 14, alternator: 8, brake: 16, tyre: 12, transmission: 10, fuel: 9, stall: 10, accident: 8, delay: 13 };
const bag = Object.entries(WEIGHT).flatMap(([k, w]) => Array(w).fill(k));

// A few "problem vehicles" get more records (gives repeat failures for the dashboard)
const hot = VEHICLES.slice(0, 6);

export const RECORDS = Array.from({ length: 200 }, (_, i) => {
  const fault = pick(bag);
  const v = fault === 'overheat' && rand() < 0.5 ? pick(hot) : rand() < 0.25 ? pick(hot) : pick(VEHICLES);
  const [source, tpl] = pick(T[fault]);
  const day = 1 + Math.floor(rand() * 60);
  const d = new Date(Date.UTC(2026, 9, 1) + day * 864e5);
  const text = tpl
    .replace('{veh}', v.plate)
    .replace('{km}', String(20 + Math.floor(rand() * 180)))
    .replace('{temp}', String(104 + Math.floor(rand() * 18)))
    .replace('{volt}', (10.6 + rand() * 1.2).toFixed(1))
    .replace('{city}', v.city)
    .replace('{cargoL}', v.cargo.toLowerCase());
  return { id: `REC-${String(i + 1).padStart(4, '0')}`, date: d.toISOString().slice(0, 10), source, city: v.city, vehicleId: v.plate, cargo: v.cargo, text };
}).sort((a, b) => a.date.localeCompare(b.date));

export const MANUALS = [
  { id: 'MAN-01', title: 'Procedure for radiator inspection', tags: 'radiator coolant cooling overheating leak hose',
    text: '1) Park on level ground and let the engine cool for 30 minutes. 2) Check coolant level in the expansion tank. 3) Inspect radiator core and hoses for cracks, green residue or leakage. 4) Pressure-test the cap at 0.9–1.1 bar. 5) Check radiator fan operation at 95°C. 6) Replace damaged hoses and flush coolant every 40,000 km.' },
  { id: 'MAN-02', title: 'Engine overheating troubleshooting', tags: 'overheating temperature hot heated thermostat fan coolant boiling red mark',
    text: 'If temperature gauge enters the red zone: stop safely, idle 1 minute, then switch off. Do not open the radiator cap when hot. Probable causes in order: low coolant / leakage, stuck thermostat, faulty radiator fan, clogged radiator, water pump failure. Repeated overheating within 30 days requires radiator and thermostat replacement.' },
  { id: 'MAN-03', title: 'Battery and charging system test', tags: 'battery voltage alternator charging starting self weak light',
    text: 'Healthy battery reads 12.4–12.7V at rest and 13.8–14.4V with engine running. Below 12.0V at rest: recharge or replace. If running voltage is under 13.5V, inspect alternator belt tension and alternator output. Clean corroded terminals with baking soda solution.' },
  { id: 'MAN-04', title: 'Brake system inspection', tags: 'brake pads spongy pedal air pressure squeal noise fluid',
    text: 'Vehicle must be taken off road immediately on brake complaints. Check air pressure (min 6.5 bar), brake fluid level, pad thickness (replace below 3 mm), and bleed lines if pedal is spongy. Squealing indicates worn pads or glazed drums.' },
  { id: 'MAN-05', title: 'Roadside tyre change and puncture SOP', tags: 'tyre tire puncture burst flat wheel roadside',
    text: 'Switch on hazard lights and place warning triangle 50 m behind. Loosen wheel nuts before jacking. Fit the spare, torque nuts to 450 Nm in a star pattern and recheck after 50 km. Report burst tyres for alignment inspection.' },
  { id: 'MAN-06', title: 'Clutch and gearbox adjustment', tags: 'clutch gear gearbox slipping engaging transmission hard',
    text: 'Gear slipping under load usually indicates worn clutch plate. Hard clutch: check hydraulic fluid and release bearing. Adjust free play to 15–25 mm. Change gearbox oil every 60,000 km.' },
  { id: 'MAN-07', title: 'Fuel system diagnostics', tags: 'fuel diesel injector leak mileage smoke smell',
    text: 'Diesel smell or sudden mileage drop: inspect fuel lines and tank for leaks first. Black smoke indicates clogged injectors or air filter. Bleed the fuel system after filter replacement.' },
  { id: 'MAN-08', title: 'Accident and breakdown reporting SOP', tags: 'accident collision breakdown stopped roadside hit crash',
    text: 'Ensure driver and public safety first. Photograph the scene, record vehicle number, location and time, and inform the control room within 15 minutes. For breakdowns, the control room dispatches the nearest service partner and notifies affected customers.' },
];
