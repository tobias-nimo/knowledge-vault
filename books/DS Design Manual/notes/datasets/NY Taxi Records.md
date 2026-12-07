# New York Taxi Records
A database of every trip by every cab in one of the world's greatest cities.
![[1-6.png]]
> Representative fields: pickup and drop-off points, distances, and fares.

## What the data contains
Each ride generates two records, a **trip record** and a **fare record**, keyed to the car's medallion (license) and the driver's identifier.
- **Trip:** pickup and drop-off time/date and GPS coordinates. There is no GPS trace of the route, but it can be roughly inferred from the shortest path.
- **Fare:** metered cost including tax, surcharge, and tolls, plus the tip.

## Questions about the taxi industry
- How much do drivers make per night, and what is the distribution? Do they make more on sunny or rainy days?
- Where and when are the best places to cruise for profitable fares?
- How far do drivers travel in a night? Not exact, but the last drop-off, the next pickup, and the time between them give enough for a sound estimate.
- Which drivers take out-of-town passengers on a "ride", running up the meter on a short trip?
- How much are drivers tipped, and why? Do faster drivers get better tips? Do rich or poor neighborhoods tip more?

## Questions about the city
- **Taxi travel times as a traffic sensor:** how much slower is rush hour, and where are delays worst? Identifying problem areas is the first step toward changing traffic light timing, adding buses, or creating high-occupancy lanes.
- **Transportation flows:** where do people travel at different times of day? You can see tourists going from hotels to attractions, executives to Wall Street, and drunks returning from nightclubs.
- **Ride sharing:** it is wasteful for one rider to travel from a to b when another rider at a+ε wants the same trip. The data enables accurate simulation of a ride sharing system, to evaluate demand and cost reductions.
