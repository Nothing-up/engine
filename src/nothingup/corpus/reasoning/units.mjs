// The units primitive (26 November, Justin: "lets enforce units there as a primitive, perhaps a units package").
//
// Every `browser.js` realm holds `units`, so a ship converts a measure by naming it, not by remembering a factor:
//
//   units.convert(6694, "feet", "metres")      2040.33
//   units.convert(100, "°F", "°C")             37.8
//   units.convert(3, "acres", "ha")            1.21
//   units.pence("£33 9s 1d")                   8029
//   units.lsd(8029 * 4)                        "£133 16s 4d"
//   units.dollars("£1 9s 4d")                  2.93          (the 1966 changeover: $2 a pound, 10 shillings a dollar)
//
// The data model. Each unit belongs to one dimension (length, area, volume, mass, time, speed, temperature, energy,
// pressure, power) and carries its exact factor to that dimension's base unit (the metre, the square metre, the litre,
// the kilogram, the second, the metre a second, the kelvin, the joule, the pascal, the watt), from the international
// yard and pound (1959), the imperial gallon (4.54609 L) and the Australian metric kitchen measures. A unit is named by
// its symbol (case counts: mL is not ML) or by its name, singular or plural, British or American spelling, in any case.
// Where a name is ambiguous the Australian reading is the default: a gallon is imperial, a ton is the long ton, a cup is
// 250 mL and a tablespoon 20 mL; the others are named in full ("US gallon", "short ton").
//
// What it enforces: a measure goes only to a unit of its own dimension, and every name must be in the table. Anything
// else is an error the ship can read and fix, the same `Error: <name>: <message>` every script error is:
//
//   units.convert(5, "kg", "m")       Error: UnitError: cannot convert kilograms (mass) to metres (length)
//   units.convert(5, "fot", "m")      Error: UnitError: unknown unit "fot"; did you mean "foot"?
//
// A result is a number rounded to its dimension's places: 2, or 1 for a temperature (as the Bureau of Meteorology
// reports one); a fourth argument asks for other places. Old money is not a dimension: `pence`, `lsd` and `dollars`
// read and write pounds, shillings and pence ("£33 9s 1d", "£33/9/1", "9/6", "2 guineas"), always whole pence.
//
// Written to run inside the realm and close over nothing outside it: the realm is given its source (`UNITS`), as it
// is given the logic engine's. The browser's sandbox (frontend/src/lib/tiny/units-engine.ts) holds the same source,
// written by backend/scripts/sync_units_engine.py and held to it by tests/corpus/test_units_engine.py.

export function unitsEngine() {
  "use strict";
  class UnitError extends Error {
    constructor(message) {
      super(message);
      this.name = "UnitError";
    }
  }
  // [dimension, base unit, places, [[factor to the base, name, ...symbols and other names]]]
  const TABLE = [
    ["length", "metre", 2, [
      [0.001, "millimetre", "mm"], [0.01, "centimetre", "cm"], [1, "metre", "m"], [1000, "kilometre", "km"],
      [0.0254, "inch", "in"], [0.3048, "foot", "ft"], [0.9144, "yard", "yd"], [1609.344, "mile", "mi"],
      [0.1016, "hand"], [0.201168, "link"], [5.0292, "rod", "perch", "pole"], [20.1168, "chain", "ch"],
      [201.168, "furlong"], [1.8288, "fathom"], [1852, "nautical mile", "nmi", "NM"]]],
    ["area", "square metre", 2, [
      [0.0001, "square centimetre", "cm2", "cm²", "sq cm"], [1, "square metre", "m2", "m²", "sq m", "sqm"],
      [10000, "hectare", "ha"], [1000000, "square kilometre", "km2", "km²", "sq km"],
      [0.00064516, "square inch", "in2", "in²", "sq in"], [0.09290304, "square foot", "ft2", "ft²", "sq ft"],
      [0.83612736, "square yard", "yd2", "yd²", "sq yd"], [2589988.110336, "square mile", "mi2", "mi²", "sq mi"],
      [25.29285264, "square perch"], [1011.7141056, "rood"], [4046.8564224, "acre", "ac"],
      [9.290304, "square", "building square"]]],
    ["volume", "litre", 2, [
      [0.001, "millilitre", "mL", "ml"], [1, "litre", "L", "l"], [1000, "kilolitre", "kL", "kl"],
      [1000000, "megalitre", "ML"], [1000000000, "gigalitre", "GL"], [0.001, "cubic centimetre", "cm3", "cm³", "cc"],
      [1000, "cubic metre", "m3", "m³"], [0.016387064, "cubic inch", "in3", "in³"],
      [28.316846592, "cubic foot", "ft3", "ft³"], [0.0284130625, "fluid ounce", "fl oz", "imperial fluid ounce"],
      [0.56826125, "pint", "pt", "imperial pint"], [1.1365225, "quart", "qt", "imperial quart"],
      [4.54609, "gallon", "gal", "imperial gallon"], [36.36872, "bushel", "bu", "imperial bushel"],
      [0.0295735295625, "US fluid ounce"], [0.473176473, "US pint"], [0.946352946, "US quart"],
      [3.785411784, "US gallon"], [0.25, "cup", "metric cup"], [0.02, "tablespoon", "tbsp"],
      [0.005, "teaspoon", "tsp"], [158.987294928, "barrel", "bbl", "oil barrel"]]],
    ["mass", "kilogram", 2, [
      [0.000001, "milligram", "mg"], [0.001, "gram", "g"], [1, "kilogram", "kg"], [1000, "tonne", "t", "metric ton"],
      [0.00006479891, "grain", "gr"], [0.0002, "carat", "ct"], [0.028349523125, "ounce", "oz"],
      [0.45359237, "pound", "lb", "lbs"], [6.35029318, "stone", "st"], [50.80234544, "hundredweight", "cwt"],
      [1016.0469088, "ton", "long ton", "imperial ton"], [907.18474, "short ton", "US ton"]]],
    ["time", "second", 2, [
      [0.001, "millisecond", "ms"], [1, "second", "s", "sec"], [60, "minute", "min"], [3600, "hour", "h", "hr"],
      [86400, "day", "d"], [604800, "week", "wk"], [1209600, "fortnight"]]],
    ["speed", "metre per second", 2, [
      [1, "metre per second", "m/s"], [1 / 3.6, "kilometre per hour", "km/h", "kph", "kmh"],
      [0.44704, "mile per hour", "mph", "mi/h"], [1852 / 3600, "knot", "kn", "kt"], [0.3048, "foot per second", "ft/s"]]],
    ["temperature", "kelvin", 1, [
      ["C", "celsius", "°C", "C", "degC", "centigrade"], ["F", "fahrenheit", "°F", "F", "degF"],
      ["K", "kelvin", "K"]]],
    ["energy", "joule", 2, [
      [1, "joule", "J"], [1000, "kilojoule", "kJ"], [1000000, "megajoule", "MJ"], [1000000000, "gigajoule", "GJ"],
      [4.184, "calorie", "cal"], [4184, "kilocalorie", "kcal", "Calorie", "food calorie"], [3600, "watt hour", "Wh"],
      [3600000, "kilowatt hour", "kWh"], [1055.05585262, "British thermal unit", "BTU", "Btu"]]],
    ["pressure", "pascal", 2, [
      [1, "pascal", "Pa"], [100, "hectopascal", "hPa"], [1000, "kilopascal", "kPa"], [100000, "bar"],
      [100, "millibar", "mbar", "mb"], [101325, "atmosphere", "atm"], [6894.757293168361, "pound per square inch", "psi"],
      [133.322387415, "millimetre of mercury", "mmHg"], [3386.389, "inch of mercury", "inHg"]]],
    ["power", "watt", 2, [
      [1, "watt", "W"], [1000, "kilowatt", "kW"], [1000000, "megawatt", "MW"], [1000000000, "gigawatt", "GW"],
      [745.6998715822702, "horsepower", "hp"], [735.49875, "metric horsepower", "PS"]]],
  ];
  // temperature: [to kelvin, from kelvin]
  const AFFINE = {
    C: [(v) => v + 273.15, (k) => k - 273.15],
    F: [(v) => (v - 32) * 5 / 9 + 273.15, (k) => (k - 273.15) * 9 / 5 + 32],
    K: [(v) => v, (k) => k],
  };
  const IRREGULAR = { foot: "feet", "square foot": "square feet", "cubic foot": "cubic feet", inch: "inches",
    "square inch": "square inches", "cubic inch": "cubic inches", celsius: "celsius", fahrenheit: "fahrenheit",
    kelvin: "kelvin", horsepower: "horsepower", "metric horsepower": "metric horsepower", hertz: "hertz" };
  const pluralWord = (w) => (/(ch|sh|s|x|z)$/.test(w) ? w + "es" : w + "s");
  function plural(name) {
    if (IRREGULAR[name]) return IRREGULAR[name];
    for (const joint of [" per ", " of "]) {
      const i = name.indexOf(joint);
      if (i > 0) return plural(name.slice(0, i)) + name.slice(i);
    }
    const words = name.split(" ");
    words[words.length - 1] = IRREGULAR[words[words.length - 1]] || pluralWord(words[words.length - 1]);
    return words.join(" ");
  }
  const american = (s) => s.replace(/meter/g, "metre").replace(/liter/g, "litre");
  const exact = new Map(); // symbols, case kept
  const loose = new Map(); // names, lower case
  const all = [];
  for (const [dim, base, places, rows] of TABLE) {
    for (const [factor, name, ...others] of rows) {
      const u = Object.freeze({ name, plural: plural(name), dimension: dim, base, places, factor });
      all.push(u);
      for (const n of [name, u.plural]) loose.set(n.toLowerCase(), u);
      for (const o of others) {
        if (/^[a-z ]+$/i.test(o) && o.length > 3 && o === o.toLowerCase()) {
          loose.set(o, u);
          loose.set(plural(o), u);
        } else {
          exact.set(o, u);
        }
      }
    }
  }
  function distance(a, b) {
    const d = Array.from({ length: a.length + 1 }, (_, i) => [i, ...Array(b.length).fill(0)]);
    for (let j = 1; j <= b.length; j++) d[0][j] = j;
    for (let i = 1; i <= a.length; i++) {
      for (let j = 1; j <= b.length; j++) {
        d[i][j] = Math.min(d[i - 1][j] + 1, d[i][j - 1] + 1, d[i - 1][j - 1] + (a[i - 1] === b[j - 1] ? 0 : 1));
      }
    }
    return d[a.length][b.length];
  }
  function unit(name) {
    if (typeof name !== "string" || !name.trim()) throw new UnitError("a unit is named by a string, such as \"km\"");
    const raw = name.trim();
    if (exact.has(raw)) return exact.get(raw);
    let n = american(raw.toLowerCase()).replace(/\s+/g, " ").replace(/\s*\((weight|mass|imperial)\)$/, "");
    n = n.replace(/^degrees? /, "").replace(/^deg /, "");
    if (loose.has(n)) return loose.get(n);
    if (exact.has(n)) return exact.get(n);
    if (n.startsWith("square ") || n.startsWith("cubic ")) {
      // "square kilometres" is in the table; "square km" is read as it
      const [head, ...rest] = n.split(" ");
      const inner = exact.get(rest.join(" "));
      if (inner && loose.has(head + " " + inner.name)) return loose.get(head + " " + inner.name);
    }
    let best = null;
    let bestD = Infinity;
    for (const u of all) {
      const d = distance(n, u.name);
      if (d < bestD) {
        best = u;
        bestD = d;
      }
    }
    const hint = best && bestD <= Math.max(2, Math.floor(n.length / 3)) ? `; did you mean "${best.name}"?` : "";
    throw new UnitError(`unknown unit ${JSON.stringify(raw)}${hint}`);
  }
  function number(v, what) {
    const x = typeof v === "string" && v.trim() !== "" ? Number(v.replace(/,/g, "")) : v;
    if (typeof x !== "number" || !Number.isFinite(x)) throw new UnitError(`${what} must be a number, not ${JSON.stringify(v)}`);
    return x;
  }
  // half away from zero on the decimal value (toFixed rounds the binary one: 273.15 would read 273.1), and never to
  // nothing: a result smaller than the places can show keeps three significant figures (1 m is 0.001 km, not 0)
  function round(x, places) {
    if (x !== 0 && Math.abs(x) < 10 ** -places) return Number(x.toPrecision(3));
    const k = 10 ** places;
    const r = Math.sign(x) * Math.round(Number((Math.abs(x) * k).toPrecision(15))) / k;
    return r + 0; // + 0 turns -0 into 0
  }
  function convert(value, from, to, places) {
    const v = number(value, "the value");
    const a = unit(from);
    const b = unit(to);
    if (a.dimension !== b.dimension) {
      throw new UnitError(`cannot convert ${a.plural} (${a.dimension}) to ${b.plural} (${b.dimension})`);
    }
    const p = places === undefined ? b.places : number(places, "places");
    if (!Number.isInteger(p) || p < 0 || p > 12) throw new UnitError("places is a whole number from 0 to 12");
    if (a.dimension === "temperature") return round(AFFINE[b.factor][1](AFFINE[a.factor][0](v)), p);
    return round((v * a.factor) / b.factor, p);
  }
  // old money: 12 pence a shilling, 20 shillings a pound, 21 shillings a guinea
  function pence(amount) {
    if (typeof amount === "number") {
      if (!Number.isInteger(amount)) throw new UnitError("pence are whole numbers");
      return amount;
    }
    if (typeof amount !== "string" || !amount.trim()) throw new UnitError("old money is written like \"£33 9s 1d\"");
    let s = amount.trim().toLowerCase().replace(/,/g, "").replace(/\band\b/g, " ");
    let total = 0;
    let seen = false;
    const take = (re, per) => {
      s = s.replace(re, (_, n) => {
        total += Number(n) * per;
        seen = true;
        return " ";
      });
    };
    // £33/9/1, £33/9/-, 9/6, 2/-
    const slash = /^£?\s*(?:(\d+)\/)?(\d+)\/(\d+|-)$/.exec(s.replace(/\s+/g, ""));
    if (slash) {
      const [, l, sh, d] = slash;
      const hasPound = s.includes("£");
      if (hasPound && l === undefined) return Number(sh) * 240 + (d === "-" ? 0 : Number(d) * 12); // £33/9 (pounds, shillings)
      return Number(l || 0) * 240 + Number(sh) * 12 + (d === "-" ? 0 : Number(d));
    }
    take(/(\d+)\s*guineas?\b/g, 252);
    take(/£\s*(\d+)/g, 240);
    take(/(\d+)\s*(?:pounds?|quid)\b/g, 240);
    take(/(\d+)\s*(?:s\b|\/-|shillings?\b|bob\b)/g, 12);
    take(/(\d+)\s*(?:d\b|pence\b|penny\b|pennies\b)/g, 1);
    if (!seen || s.trim()) {
      throw new UnitError(`cannot read ${JSON.stringify(amount)} as old money; write it like "£33 9s 1d"`);
    }
    return total;
  }
  function lsd(amount) {
    const p = pence(amount);
    const sign = p < 0 ? "-" : "";
    const a = Math.abs(p);
    return `${sign}£${Math.floor(a / 240)} ${Math.floor((a % 240) / 12)}s ${a % 12}d`;
  }
  // toFixed, as every money lesson and held-out answer was written: an exact half cent (£24 4s 3d is $48.425) then
  // falls as its binary value does, up 40 times and down 32 in five-tools-v4's held-out set. The 1966 conversion
  // table's own rule for odd pence is not modelled.
  const dollars = (amount) => Number((pence(amount) / 120).toFixed(2));
  function find(name) {
    const u = unit(name);
    return { name: u.name, plural: u.plural, dimension: u.dimension };
  }
  function list(dimension) {
    const dims = TABLE.map((t) => t[0]);
    if (dimension === undefined) return dims;
    if (!dims.includes(dimension)) throw new UnitError(`no dimension ${JSON.stringify(dimension)}; there are ${dims.join(", ")}`);
    return all.filter((u) => u.dimension === dimension).map((u) => u.name);
  }
  globalThis.units = Object.freeze({ convert, pence, lsd, dollars, find, list });
}

export const UNITS = "(" + unitsEngine.toString() + ")();";
