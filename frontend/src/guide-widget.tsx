import {useEffect,useRef,useState} from 'react';
import {appendGuideTurn,canNavigate,pageNames,suggestions,type GuideContext,type GuideTurn,type Target} from './guide';
import './guide.css';
export function GuideWidget({context,onNavigate}:{context:GuideContext;onNavigate:(target:Target)=>void}){
 const [open,setOpen]=useState(false),[turns,setTurns]=useState<GuideTurn[]>([]),[question,setQuestion]=useState('');
 const input=useRef<HTMLInputElement>(null),launcher=useRef<HTMLButtonElement>(null),thread=useRef<HTMLDivElement>(null);
 useEffect(()=>{if(open)input.current?.focus()},[open]);
 useEffect(()=>{if(open&&thread.current)thread.current.scrollTop=thread.current.scrollHeight},[open,turns]);
 function close(){setOpen(false);launcher.current?.focus()}
 function ask(q:string){if(!q.trim())return;setTurns(t=>appendGuideTurn(t,q,context));setQuestion('');input.current?.focus()}
 function navigate(target:Target){if(!canNavigate(target,context))return;onNavigate(target);close()}
 return <div className="helpwidget guide-widget">
  {open&&<section id="aeron-dashboard-guide" className="guide-panel" role="region" aria-label="Dashboard Guide" onKeyDown={e=>{if(e.key==='Escape'){e.stopPropagation();close()}}}>
   <div className="guide-header"><div className="guide-mark" aria-hidden="true">✦</div><div className="guide-heading"><h3>Dashboard Guide</h3><small>Local interface assistant</small></div><button className="guide-icon" onClick={()=>{setTurns([]);setQuestion('');input.current?.focus()}} title="Clear chat" aria-label="Clear guide chat" disabled={!turns.length&&!question}>↺</button><button className="guide-icon" onClick={close} aria-label="Close Dashboard Guide">×</button></div>
   <div className="guide-context"><span className="guide-dot" aria-hidden="true"/>Viewing {pageNames[context.page]}{(context.page==='engine'||context.page==='sensors')&&context.fleetReady?` · TF-${String(context.engineId).padStart(3,'0')}`:''}</div>
   <div className="guide-thread" ref={thread} role="log" aria-label="Guide conversation" aria-live="polite" aria-relevant="additions text">
    <div className="guide-answer"><span className="guide-speaker">AERON GUIDE</span><p>I can help you find features, understand controls and navigate this dashboard. For actual predictions and engineering analysis, use Engineering Copilot.</p></div>
    {turns.map((t,i)=><div className="guide-turn" key={`${i}-${t.question}`}><div className="guide-question">{t.question}</div><div className="guide-answer"><span className="guide-speaker">AERON GUIDE · {pageNames[t.page]}</span><p>{t.answer.text}</p>{t.answer.actions.length>0&&<div className="guide-actions">{t.answer.actions.map(a=><button key={a.target} disabled={!canNavigate(a.target,context)} title={!canNavigate(a.target,context)?'Load the fleet snapshot first':undefined} onClick={()=>navigate(a.target)}>{a.label} <span aria-hidden="true">↗</span></button>)}</div>}</div></div>)}
   </div>
   <div className="guide-suggestions" aria-label="Suggested questions for this page">{suggestions[context.page].map(q=><button key={q} onClick={()=>ask(q)}>{q}</button>)}</div>
   <form className="guide-compose" onSubmit={e=>{e.preventDefault();ask(question)}}><label className="guide-sr" htmlFor="guide-question">Ask about the dashboard</label><input id="guide-question" ref={input} value={question} maxLength={500} onChange={e=>setQuestion(e.target.value)} placeholder="Ask how to use AERON…"/><button type="submit" disabled={!question.trim()} aria-label="Send guide question">↑</button></form>
   <div className="guide-footer">Interface help only · Last 20 turns · No model inference</div>
  </section>}
  <button ref={launcher} className="helpbutton guide-launch" aria-expanded={open} aria-controls={open?'aeron-dashboard-guide':undefined} onClick={()=>open?close():setOpen(true)}><span aria-hidden="true">{open?'×':'✦'}</span> {open?'Close guide':'Dashboard Guide'}</button>
 </div>
}
