// Channel ordering from C-MAPSS published sensor tables. Values are not converted.
export const sensorMeta = [
 [1,'T2','Fan inlet total temperature','°R','Fan / bypass'],
 [2,'T24','Low-pressure compressor outlet temperature','°R','Compression'],
 [3,'T30','High-pressure compressor outlet temperature','°R','Compression'],
 [4,'T50','Low-pressure turbine outlet temperature','°R','Turbines'],
 [5,'P2','Fan inlet pressure','psia','Fan / bypass'],
 [6,'P15','Bypass duct total pressure','psia','Fan / bypass'],
 [7,'P30','High-pressure compressor outlet total pressure','psia','Compression'],
 [8,'Nf','Fan rotational speed','rpm','Fan / bypass'],
 [9,'Nc','Core rotational speed','rpm','Core / fuel'],
 [10,'epr','Engine pressure ratio (P50/P2)','ratio','Core / fuel'],
 [11,'Ps30','High-pressure compressor outlet static pressure','psia','Compression'],
 [12,'phi','Fuel flow to Ps30 ratio','pps/psi','Core / fuel'],
 [13,'NRf','Corrected fan speed','rpm','Fan / bypass'],
 [14,'NRc','Corrected core speed','rpm','Core / fuel'],
 [15,'BPR','Bypass ratio','ratio','Fan / bypass'],
 [16,'farB','Burner fuel–air ratio','ratio','Core / fuel'],
 [17,'htBleed','Bleed enthalpy','dataset units (unspecified)','Core / fuel'],
 [18,'Nf_dmd','Demanded fan speed','rpm','Fan / bypass'],
 [19,'PCNfR_dmd','Demanded corrected fan speed','dataset units (unconfirmed)','Fan / bypass'],
 [20,'W31','High-pressure turbine coolant bleed','lbm/s','Turbines'],
 [21,'W32','Low-pressure turbine coolant bleed','lbm/s','Turbines'],
] as const;
export type Sensor = typeof sensorMeta[number];
export const channels = sensorMeta.map(s=>`sensor_${s[0]}`);
export type SensorRow = {cycle:number;[key:string]:number};
export type SensorHistory = {engine_id:number;history:SensorRow[];observations:number};
function record(x:unknown):Record<string,unknown>{if(!x||typeof x!=='object'||Array.isArray(x))throw Error('Invalid sensor data object');return x as Record<string,unknown>}
export function parseSensors(raw:unknown,id:number,expectedCycles:number):SensorHistory{
 const r=record(raw); if(r.dataset!=='FD001'||r.split!=='test'||r.research_only!==true||r.engine_id!==id||r.observations!==expectedCycles||!Number.isInteger(expectedCycles)||expectedCycles<1)throw Error('Sensor response does not match selected asset');
 if(!Array.isArray(r.channels)||r.channels.length!==21||channels.some((c,i)=>r.channels instanceof Array&&r.channels[i]!==c)||!Array.isArray(r.history)||r.history.length!==expectedCycles)throw Error('Missing channels or observations');
 const history=r.history.map((x,i)=>{const v=record(x);if(v.cycle!==i+1)throw Error('Non-contiguous observed cycles');const row:SensorRow={cycle:i+1};for(const c of channels){const n=v[c];if(typeof n!=='number'||!Number.isFinite(n))throw Error('Invalid sensor measurement');row[c]=n;}return row;});return {engine_id:id,observations:expectedCycles,history};
}
export type Mode='raw'|'rolling'|'deviation';
export function sensorSeries(rows:SensorRow[],channel:string,mode:Mode):number[]{
 if(!channels.includes(channel)||!['raw','rolling','deviation'].includes(mode))throw Error('Unknown channel or mode');
 return rows.map((r,i)=>mode==='raw'?r[channel]:mode==='deviation'?r[channel]-rows[0][channel]:rows.slice(Math.max(0,i-9),i+1).reduce((a,x)=>a+x[channel],0)/Math.min(i+1,10));
}
export function sensorCsv(rows:SensorRow[]):string{return [['cycle',...channels].join(','),...rows.map(r=>[r.cycle,...channels.map(c=>r[c])].join(','))].join('\r\n')}
