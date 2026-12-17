/** Project identity and illustrative maintenance organization. These roles are not actual staff. */
export const projectAuthor = {name:'Khushi Sahu',initials:'KS',role:'Project creator & developer'} as const;
export const demoTeam = [
 {name:'Aarav Mehta',role:'Fleet operations manager',group:'Management',responsibility:'Coordinates review capacity and prioritization.'},
 {name:'Maya Rao',role:'Maintenance planning lead',group:'Management',responsibility:'Reviews maintenance candidates and unresolved urgent flags.'},
 {name:'Ishaan Verma',role:'Propulsion engineer',group:'Engineering',responsibility:'Interprets engine assessments and propulsion-system context.'},
 {name:'Ananya Iyer',role:'Reliability engineer',group:'Engineering',responsibility:'Reviews degradation trends, anomaly flags and model uncertainty.'},
 {name:'Rohan Shah',role:'Condition monitoring engineer',group:'Engineering',responsibility:'Examines recorded sensor measurements and changes across cycles.'},
] as const;
export const aviationPhotos = {
 aircraft:{file:'aircraft.jpg',title:'Aircraft in flight',alt:'NASA Boeing 757 research aircraft in flight over Langley',credit:'NASA / Langley Research Center',license:'Public domain (US)',source:'https://commons.wikimedia.org/wiki/File:NASA_B-757_aircraft_-_EL-1999-00109.jpg',url:'https://upload.wikimedia.org/wikipedia/commons/1/1c/NASA_B-757_aircraft_-_EL-1999-00109.jpg'},
 fan:{file:'fan.jpg',title:'Turbofan front fan',alt:'CFM56 turbofan engine on display at the Paris Air Show',credit:'David Monniaux',license:'CC BY-SA 2.0',licenseUrl:'https://creativecommons.org/licenses/by-sa/2.0/',source:'https://commons.wikimedia.org/wiki/File:CFM56_dsc04641.jpg',url:'https://upload.wikimedia.org/wikipedia/commons/2/23/CFM56_dsc04641.jpg'},
 engine:{file:'engine.jpg',title:'Turbofan assembly',alt:'Large turbofan engine displayed at the National Air and Space Museum',credit:'Stéphane Gallay',license:'CC BY 2.0',licenseUrl:'https://creativecommons.org/licenses/by/2.0/',source:'https://commons.wikimedia.org/wiki/File:Turbofan_jet_engine.jpg',url:'https://upload.wikimedia.org/wikipedia/commons/a/ab/Turbofan_jet_engine.jpg'},
} as const;
export type PhotoKey=keyof typeof aviationPhotos;
