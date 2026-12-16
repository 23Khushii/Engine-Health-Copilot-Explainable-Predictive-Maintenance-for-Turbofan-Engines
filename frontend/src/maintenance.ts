import type {Engine} from './fleet';
export function reviewGroups(engines:Engine[]){const urgent=(e:Engine)=>e.Maintenance_Priority==='Immediate'||e.Maintenance_Priority==='Urgent';return {selected:engines.filter(e=>e.Selected_For_Review),unselectedUrgent:engines.filter(e=>urgent(e)&&!e.Selected_For_Review),anomalies:engines.filter(e=>e.Persistent_Alert)};}
