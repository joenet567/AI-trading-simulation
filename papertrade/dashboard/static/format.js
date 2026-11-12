// Number, date and time formatting. Market times are shown in New York time; "your time"
// is the browser's own zone.

export const NY = 'America/New_York';
export const LOCAL_TZ = Intl.DateTimeFormat().resolvedOptions().timeZone || 'UTC';

export const isNum = (x) => typeof x === 'number' && Number.isFinite(x);
const fixed = (digits) => new Intl.NumberFormat('en-US', { minimumFractionDigits: digits, maximumFractionDigits: digits });
const MONEY0 = new Intl.NumberFormat('en-US', { style: 'currency', currency: 'USD', maximumFractionDigits: 0 });
const MONEY2 = new Intl.NumberFormat('en-US', { style: 'currency', currency: 'USD', minimumFractionDigits: 2, maximumFractionDigits: 2 });
const COMPACT = new Intl.NumberFormat('en-US', { notation: 'compact', maximumFractionDigits: 1 });
export const DASH = '–';
const MINUS = '−';

function signed(value, digits, forceSign) {
  const rounded = Number(Math.abs(value).toFixed(digits));
  const sign = rounded === 0 ? '' : value < 0 ? MINUS : forceSign ? '+' : '';
  return `${sign}${fixed(digits).format(rounded)}`;
}

/** 0.0123 -> "1.23%"; with sign: "+1.23%". */
export function pct(x, digits = 2, withSign = false) {
  return isNum(x) ? `${signed(x * 100, digits, withSign)}%` : DASH;
}
/** Percentage points: 0.0086 -> "+0.86 pts". */
export function points(x, digits = 2) {
  return isNum(x) ? `${signed(x * 100, digits, true)} pts` : DASH;
}
export function num(x, digits = 2) {
  return isNum(x) ? signed(x, digits, false) : DASH;
}
export function int(x) {
  return isNum(x) ? fixed(0).format(x) : DASH;
}
export function compact(x) {
  if (!isNum(x)) return DASH;
  return Math.abs(x) < 1000 ? fixed(0).format(x) : COMPACT.format(x);
}
export function money(x, cents = false) {
  if (!isNum(x)) return DASH;
  return (cents ? MONEY2 : MONEY0).format(x).replace('-', MINUS);
}
/** Small dollar amounts such as the cost of one LLM call. */
export function usd(x) {
  if (!isNum(x)) return DASH;
  if (x !== 0 && Math.abs(x) < 0.01) return `$${x.toFixed(4)}`;
  return MONEY2.format(x);
}
export function seconds(ms) {
  return isNum(ms) ? `${fixed(ms < 10000 ? 1 : 0).format(ms / 1000)} s` : DASH;
}
export function bytes(n) {
  if (!isNum(n)) return DASH;
  if (n < 1024 * 1024) return `${fixed(0).format(n / 1024)} KB`;
  return `${fixed(1).format(n / 1024 / 1024)} MB`;
}
export function ordinal(n) {
  const r = Math.round(n);
  const tens = r % 100;
  const suffix = tens >= 11 && tens <= 13 ? 'th' : { 1: 'st', 2: 'nd', 3: 'rd' }[r % 10] || 'th';
  return `${r}${suffix}`;
}

// ---------------------------------------------------------------- dates (ISO dates, no zone)

function parseDay(day) {
  const [y, m, d] = day.split('-').map(Number);
  return new Date(Date.UTC(y, m - 1, d, 12));
}
const DAY_LABEL = new Intl.DateTimeFormat('en-GB', { weekday: 'short', day: 'numeric', month: 'short', timeZone: 'UTC' });
const DAY_LONG = new Intl.DateTimeFormat('en-GB', { weekday: 'long', day: 'numeric', month: 'long', year: 'numeric', timeZone: 'UTC' });
const DAY_SHORT = new Intl.DateTimeFormat('en-GB', { day: 'numeric', month: 'short', timeZone: 'UTC' });

export const dayLabel = (day) => (day ? DAY_LABEL.format(parseDay(day)).replace(',', '') : DASH);
export const dayLong = (day) => (day ? DAY_LONG.format(parseDay(day)).replace(',', '') : DASH);
export const dayShort = (day) => (day ? DAY_SHORT.format(parseDay(day)) : DASH);

// ---------------------------------------------------------------- instants (UTC ISO strings)

const formatters = new Map();
function fmt(tz, options) {
  const key = `${tz}|${JSON.stringify(options)}`;
  if (!formatters.has(key)) formatters.set(key, new Intl.DateTimeFormat('en-GB', { ...options, timeZone: tz }));
  return formatters.get(key);
}
const toDate = (iso) => new Date(iso);

export const clock = (iso, tz = NY) => (iso ? fmt(tz, { hour: '2-digit', minute: '2-digit', hourCycle: 'h23' }).format(toDate(iso)) : DASH);
export const clockSec = (iso, tz = NY) =>
  iso ? fmt(tz, { hour: '2-digit', minute: '2-digit', second: '2-digit', hourCycle: 'h23' }).format(toDate(iso)) : DASH;
const weekday = (iso, tz) => fmt(tz, { weekday: 'short' }).format(toDate(iso));
const dayKey = (iso, tz) => fmt(tz, { year: 'numeric', month: '2-digit', day: '2-digit' }).format(toDate(iso));
export const dateTime = (iso, tz = NY) =>
  iso ? `${fmt(tz, { weekday: 'short', day: 'numeric', month: 'short' }).format(toDate(iso)).replace(',', '')}, ${clock(iso, tz)}` : DASH;

/** True when the browser is on New York time at that instant. */
export function sameAsNewYork(iso) {
  return dateTime(iso, NY) === dateTime(iso, LOCAL_TZ);
}

/** "09:00 New York (01:00 Fri your time)". */
export function bothTimes(iso) {
  if (!iso) return DASH;
  const ny = `${clock(iso, NY)} New York`;
  if (sameAsNewYork(iso)) return ny;
  const day = dayKey(iso, NY) === dayKey(iso, LOCAL_TZ) ? '' : ` ${weekday(iso, LOCAL_TZ)}`;
  return `${ny} (${clock(iso, LOCAL_TZ)}${day} your time)`;
}

/** "in 3 h 05 min" or "12 min ago". */
export function relative(fromIso, toIso) {
  const minutes = Math.round((toDate(toIso) - toDate(fromIso)) / 60000);
  const abs = Math.abs(minutes);
  const days = Math.floor(abs / 1440);
  const hours = Math.floor((abs % 1440) / 60);
  const mins = abs % 60;
  let text;
  if (abs < 1) text = 'less than a minute';
  else if (days) text = `${days} d ${hours} h`;
  else if (hours) text = `${hours} h ${String(mins).padStart(2, '0')} min`;
  else text = `${mins} min`;
  return minutes >= 0 ? `in ${text}` : `${text} ago`;
}
