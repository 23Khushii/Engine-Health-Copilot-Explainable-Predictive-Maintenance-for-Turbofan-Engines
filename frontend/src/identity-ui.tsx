import {useState,type ReactNode} from 'react';
import {aviationPhotos,projectAuthor,demoTeam,type PhotoKey} from './identity';
import './identity.css';

export function AviationPhoto({photo,fallback}: {photo:PhotoKey;fallback?:ReactNode}){
 const [failed,setFailed]=useState(false);
 const p=aviationPhotos[photo];
 return <figure className={'aviation-photo aviation-'+photo}>
  {!failed?<img src={`/media/${p.file}`} alt={p.alt} onError={()=>setFailed(true)} decoding="async"/>:<div className="aviation-fallback">{fallback??<span>Reference photograph not installed</span>}<small>Run the aviation photo setup script and refresh.</small></div>}
  <figcaption><strong>{p.title}</strong><span>Reference image · not the selected FD001 asset</span><span><a href={p.source} target="_blank" rel="noreferrer">{p.credit} ↗</a> · {'licenseUrl' in p?<a href={p.licenseUrl} target="_blank" rel="noreferrer">{p.license}</a>:p.license}</span></figcaption>
 </figure>;
}
export function AuthorCredit({onOpen}:{onOpen:()=>void}){
 return <div className="identity-top"><button type="button" className="identity-author" onClick={onOpen} aria-label="Project and team information, developed by Khushi Sahu"><span className="identity-avatar" aria-hidden="true">{projectAuthor.initials}</span><span><small>Developed by</small><strong>{projectAuthor.name}</strong></span></button></div>;
}
export function ProjectTeam(){
 return <section className="panel identity-team" id="team" aria-labelledby="team-title"><div className="panelhead"><div><div className="eyebrow">AERON / PEOPLE & RESPONSIBILITIES</div><h2 id="team-title">Project & Engineering Team</h2></div></div>
 <div className="identity-owner"><span className="identity-avatar" aria-hidden="true">{projectAuthor.initials}</span><div><h3>{projectAuthor.name}</h3><p>{projectAuthor.role} · AERON</p><small>Independent predictive-maintenance research project</small></div></div>
 <p className="identity-disclosure">Illustrative operations roster: the names below are fictional examples, not actual AERON staff, licensed engineers or maintenance signatories. No review or approval is implied.</p>
 {(['Management','Engineering'] as const).map(group=><div className="identity-group" key={group}><h3>{group==='Management'?'Managing team':'Engineering team'}</h3><div className="identity-team-grid">{demoTeam.filter(m=>m.group===group).map(m=><article className="identity-person" key={m.name}><span className="identity-avatar" aria-hidden="true">{m.name.split(' ').map(s=>s[0]).join('')}</span><div><h4>{m.name}</h4><small>{m.role} · Demo</small><p>{m.responsibility}</p></div></article>)}</div></div>)}
 </section>;
}
