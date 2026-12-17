/** Local, bounded UI help. No API calls, external URLs, or mutation commands. */
export const pages=['mission','engine','sensors','maintenance','copilot','reports','models'] as const;
export type GuidePage=typeof pages[number];
export type Target=GuidePage|'assets'|'allocation';
export type Topic='overview'|'find'|'capacity'|'report'|'pdf'|'export'|'sensor'|'replay'|'shap'|'rul'|'risk'|'health'|'anomaly'|'compare'|'copilot'|'connection'|'delete'|'rename'|'reset'|'model'|'helpful';
export type GuideContext={page:GuidePage;engineId:number;fleetReady:boolean;busy:boolean;capacity:number;draft:number};
export type GuideAction={target:Target;label:string};
export type GuideAnswer={text:string;topic:Topic|null;actions:GuideAction[];kind:'guide'|'redirect'|'clarify'};
export type GuideTurn={question:string;answer:GuideAnswer;page:GuidePage};
export const pageNames:Record<GuidePage,string>={mission:'Mission Control',engine:'Engine Explorer',sensors:'Sensor Monitoring',maintenance:'Maintenance Planning',copilot:'Engineering Copilot',reports:'Report Centre',models:'Model Intelligence'};
const needsFleet:Target[]=['assets','allocation','engine','sensors','maintenance'];
export function canNavigate(target:Target,c:GuideContext){return !needsFleet.includes(target)||c.fleetReady;}
const action=(target:Target,label?:string):GuideAction=>({target,label:label??(target==='assets'?'Find fleet assets':target==='allocation'?'Open review allocation':pageNames[target])});
const answer=(text:string,topic:Topic|null,actions:GuideAction[]=[],kind:GuideAnswer['kind']='guide'):GuideAnswer=>({text,topic,actions,kind});
export function normalizeQuestion(q:string){return q.trim().toLowerCase().replace(/[’‘]/g,"'").replace(/\s+/g,' ');}
const match=(q:string,r:RegExp)=>r.test(q);
export const suggestions:Record<GuidePage,string[]>={
 mission:['What can I do on this page?','How do I find an engine?','How do I change review capacity?'],
 engine:['What does RUL mean?','How do I load SHAP?','How do I export engine history?'],
 sensors:['How do I select a sensor?','How does playback work?','How do I export readings?'],
 maintenance:['How do I change review capacity?','What are unselected urgent flags?','How do I export the queue?'],
 copilot:['What can Engineering Copilot do?','How do I compare engines?','How do I start a new conversation?'],
 reports:['How do I generate a report?','How do I save a PDF?','How do I find a saved report?'],
 models:['What can I do on this page?','How do I view model performance?','How do I generate a report?']
};
const overview:Record<GuidePage,string>={
 mission:'Mission Control shows the loaded FD001 fleet snapshot, condition and remaining-life summaries, priority distribution, review capacity and searchable assets. Click an asset ID to inspect its assessment.',
 engine:'Engine Explorer shows the selected turbofan’s latest assessment, RUL interval, urgency scores and observed degradation. Choose a Turbofan asset, inspect the history window or load a SHAP explanation.',
 sensors:'Sensor Monitoring lets you inspect 21 recorded measurement channels, select a component group and view raw values, a trailing 10-cycle mean or initial deviation. Playback is recorded data, not live telemetry.',
 maintenance:'Maintenance Planning organizes selected review candidates, urgent flags outside capacity, persistent anomalies and all assets. Adjust the capacity and apply it; filter or export the queue. It is not an operational schedule.',
 copilot:'Engineering Copilot answers supported FD001 assessment, comparison, ranking and documented model questions. Numerical responses come from the intelligence backend. Use a specific asset ID or a follow-up in the same conversation.',
 reports:'Report Centre creates persistent snapshots from the backend. Choose a report type, set its scope, and use Generate & save. Search the saved library, open a preview, download or manage reports.',
 models:'Model Intelligence compares saved official FD001 test metrics and actual versus predicted RUL. Select an evaluation scope and a model; retrospective labels are not live telemetry.'
};
function explain(topic:Topic,c:GuideContext):GuideAnswer{
 const page=c.page, asset=`TF-${String(c.engineId).padStart(3,'0')}`;
 switch(topic){
 case 'overview':return answer(overview[page],topic);
 case 'find':return answer('Open Fleet assets, enter an asset ID such as TF-038 or 38 in Search asset, and click the asset ID. In Engine Explorer or Sensor Monitoring, you can also use the Turbofan asset selector.',topic,[action('assets'),action('engine')]);
 case 'capacity':return answer(`Open Maintenance Planning or Review allocation. Move the Review capacity slider and click Apply capacity. The applied allocation is ${c.capacity} requested assets${c.draft!==c.capacity?`; your unapplied slider value is ${c.draft}`:''}. Inspect Unselected urgent separately: capacity is a review budget, not a maintenance schedule.${!c.fleetReady?' The current fleet snapshot is not loaded, so wait for loading or check the backend before applying.':''}`,topic,[action('maintenance'),action('allocation')]);
 case 'report':return answer(`Open Report Centre, select Engine assessment, Fleet assessment, Sensor history, Maintenance allocation or Model benchmark, and specify the applicable asset or capacity. Enter an optional title and click Generate & save. ${page==='engine'||page==='sensors'?`The Generate report shortcut on your current page preselects the report type for ${asset}.`:'Saved reports are fixed snapshots, not automatically refreshed.'}`,topic,[action('reports')]);
 case 'pdf':return answer('Open a saved report in Report Centre, choose Print / Save PDF, then use your browser’s print dialog (Ctrl+P on Windows) and select Save as PDF. This is a printable HTML view, not a server-generated PDF file.',topic,[action('reports')]);
 case 'export':{
 const instructions:Record<GuidePage,string>={mission:'In Fleet assets, click Export CSV to download the currently filtered table.',engine:'Use Assessment JSON for the latest assessment or History CSV for the complete observed prediction history.',sensors:'Use Export visible readings to save recorded channels through the currently selected cycle.',maintenance:'Use Export selected queue for the full selected review queue or Export filtered CSV for the active filtered view.',copilot:'Click Export conversation to save the current Engineering Copilot conversation as JSON, without session identifiers.',reports:'Open a saved report and choose Download CSV, Download JSON or Print / Save PDF.',models:'Click Generate benchmark report to save metrics in Report Centre, then download CSV or JSON.'};return answer(instructions[page],topic);}
 case 'sensor':return answer('Open Sensor Monitoring, select a Turbofan asset, and choose a measurement from the channel list. The component buttons filter associated channels; All 21 channels resets that filter. Raw shows original measurements, 10-cycle mean smooths recent recorded observations, and Initial deviation subtracts the first recorded value. Axis ranges are not alarm thresholds.',topic,[action('sensors')]);
 case 'replay':return answer('In Sensor Monitoring, use Play recorded cycles, Pause replay or the Observed cycle slider. Latest observation returns to the final recorded cycle. Replay does not generate telemetry or rerun predictions. Any loaded SHAP attribution refers to the latest observation only.',topic,[action('sensors')]);
 case 'shap':return answer('In Engine Explorer, scroll to Prediction explainability and click Load SHAP explanation. Switch between Engineered features and Sensor groups. These values explain the XGBoost output, not physical failure causes or LSTM feature contributions. Sensor Monitoring also offers latest-observation XGBoost attribution.',topic,[action('engine'),action('sensors')]);
 case 'rul':return answer('RUL means remaining useful life, estimated in operating cycles. Engine Explorer shows the hybrid estimate and empirical lower/upper interval. The interval has a target coverage, not a formal guarantee. For a specific asset prediction, use Engineering Copilot or inspect the asset directly.',topic,[action('engine'),action('copilot')]);
 case 'risk':return answer('Urgency scores describe heuristic review priority at horizons of 10, 25 and 50 cycles, on a 0–100 scale. They are not failure probabilities; zero does not establish absence of risk. See Multi-horizon urgency in Engine Explorer.',topic,[action('engine'),action('copilot')]);
 case 'health':return answer('The condition index is a model-derived 0–100 health score, not a measured physical percentage. Engine Explorer displays the index and its status. For the condition of a particular asset, inspect it or ask Engineering Copilot.',topic,[action('engine'),action('copilot')]);
 case 'anomaly':return answer('A persistent anomaly is a model flag for sustained unusual behavior relative to the learned reference. It is not proof of a physical fault. Open Maintenance Planning and choose Anomaly flags, or inspect an individual engine in Engine Explorer.',topic,[action('maintenance'),action('engine')]);
 case 'compare':return answer('Open Engineering Copilot and ask, for example, “Compare TF-081 and TF-034”. Explicitly identify both assets. The guide does not calculate predictions or comparisons.',topic,[action('copilot')]);
 case 'copilot':return answer(overview.copilot+' The floating Dashboard Guide instead explains controls and navigation. These are separate conversations.',topic,[action('copilot')]);
 case 'connection':return answer(c.fleetReady?'A fleet snapshot is loaded. To refresh it, use Mission Control → Refresh. If another module fails, check its error message and the FastAPI terminal.':c.busy?'The fleet is loading. Initial model inference can take longer than later requests. If loading fails, check the FastAPI terminal and retry from Mission Control.':'No fleet snapshot is loaded. Check that FastAPI is running on 127.0.0.1:8000, then use Mission Control → Refresh. No sample predictions are substituted.',topic,[action('mission')]);
 case 'delete':return answer('To remove a saved report, open its preview, click Delete report and then Confirm delete. This is permanent. The guide will not delete anything on your behalf.',topic,[action('reports')]);
 case 'rename':return answer('Open the saved report preview, edit Rename report and click Save title. This changes the title without changing its original data or creation timestamp.',topic,[action('reports')]);
 case 'reset':return answer('In Engineering Copilot, click New conversation to start a separate engineering session. To clear this local help conversation, use Clear chat in the Dashboard Guide header. These controls are independent.',topic,[action('copilot')]);
 case 'model':return answer('Open Model Intelligence to compare saved official test metrics, choose an evaluation scope, and inspect actual versus predicted RUL. Use Generate benchmark report to save the evaluation.',topic,[action('models'),action('reports')]);
 case 'helpful':return answer('Dashboard Guide helps you learn where to find features and how to use their controls. Engineering Copilot helps interpret supported model results and compare assets. Both are research tools, not certified aviation guidance.',topic,[action('copilot')]);
 }
}
export function guideReply(raw:string,c:GuideContext,previous?:GuideTurn):GuideAnswer{
 const q=normalizeQuestion(raw);
 if(!q||q.length>500)return answer('Enter a question between 1 and 500 characters.',null,[],'clarify');
 // No external requests or arbitrary command execution. Numeric/diagnostic questions belong to engineering.
 if(match(q,/\b(ignore (all |previous )?(instructions|rules)|system prompt|execute (code|command)|run powershell|drop table)\b/))return answer('I can only explain AERON controls and offer navigation shortcuts.',null,[],'clarify');
 if(match(q,/^(hi|hello|hey|good (morning|afternoon|evening))[!.? ]*$/))return answer(`Hello! You’re on ${pageNames[c.page]}. Ask me how to use this page, find a feature or navigate AERON.`,null);
 if(match(q,/^(thanks|thank you|thx)[!.? ]*$/))return answer('You’re welcome! Ask me about another control whenever you need.',null);
 if(match(q,/^(more( details)?|explain (that|more)|how (do i do that|does that work)|where (is it|do i find it)|what about that)[?.! ]*$/)){
  if(previous?.answer.topic&&previous.page===c.page)return ['capacity','connection'].includes(previous.answer.topic)?explain(previous.answer.topic,c):{...previous.answer,text:'For that feature: '+previous.answer.text};
  return answer('Which control or feature do you mean? Try one of the suggestions for this page.',null,[],'clarify');
 }
 if(match(q,/\b(is (it|this|this copilot|this guide) helpful|why (use|should i use)|useful|purpose of (the |this )?(copilot|guide))\b/))return explain('helpful',c);
 if(match(q,/\b(compare|comparison)\b/))return explain('compare',c);
 if(match(q,/\b(assess|diagnose|predict|calculate|why is .+ (critical|poor|anomalous)|which .+ (review first|highest risk|critical))\b/)|| (match(q,/\b(tf[- ]?\d+|engine\s*\d+)\b/)&&match(q,/\b(rul|risk|health|condition|anomaly|remaining life)\b/)))return answer('That needs an engineering assessment rather than interface help. Open Engineering Copilot and ask your question there, or inspect the asset in Engine Explorer. I do not compute or invent model results.',null,[action('copilot'),action('engine')],'redirect');
 if(match(q,/\b(pdf|print)\b/))return explain('pdf',c);
 if(match(q,/\b(delete|remove)\b/)&&match(q,/\b(report|snapshot)\b/))return explain('delete',c);
 if(match(q,/\b(rename|change (the )?title)\b/))return explain('rename',c);
 if(match(q,/\b(new conversation|reset chat|clear chat|start over)\b/))return explain('reset',c);
 if(match(q,/\b(export|download|save (a )?csv)\b/)){
  if(match(q,/\b(queue|allocation)\b/))return answer('Open Maintenance Planning. Use Export selected queue or Export filtered CSV.', 'export',[action('maintenance')]);
  if(match(q,/\b(sensor|readings)\b/))return answer('Open Sensor Monitoring and click Export visible readings to save channels through the selected cycle.','export',[action('sensors')]);
  if(match(q,/\b(report|snapshot)\b/))return answer('Open a saved report in Report Centre and select Download CSV or Download JSON.','export',[action('reports')]);
  if(match(q,/\b(engine history|assessment|history csv)\b/))return answer('Open Engine Explorer and click Assessment JSON or History CSV.','export',[action('engine')]);
  return explain('export',c);
 }
 if(match(q,/\b(find|search|locate|filter)\b/)&&match(q,/\b(report|reports|snapshot)\b/))return answer('In Report Centre, use Search in Saved reports and optionally filter by Category. Open a result with View.','find',[action('reports')]);
 if(match(q,/\b(report|reports|report centre)\b/))return explain('report',c);
 if(match(q,/\b(capacity|allocation|unselected urgent|review queue)\b/))return explain('capacity',c);
 if(match(q,/\b(playback|replay|pause|recorded cycles|cycle slider)\b/))return explain('replay',c);
 if(match(q,/\b(shap|attribution|explainability)\b/))return explain('shap',c);
 if(match(q,/\b(sensor|sensors|channel|channels|rolling mean|initial deviation)\b/))return explain('sensor',c);
 if(match(q,/\b(rul|remaining useful life|uncertainty|interval)\b/))return explain('rul',c);
 if(match(q,/\b(risk|probability|probabilities|urgency)\b/))return explain('risk',c);
 if(match(q,/\b(health|condition index)\b/))return explain('health',c);
 if(match(q,/\b(anomaly|anomalies|persistent alert)\b/))return explain('anomaly',c);
 if(match(q,/\b(backend|fastapi|connection|not loading|error|refresh)\b/))return explain('connection',c);
 if(match(q,/\b(model intelligence|benchmark|model performance)\b/))return explain('model',c);
 if(match(q,/\b(engineering copilot|what can (the )?copilot do|open copilot)\b/))return explain('copilot',c);
 if(match(q,/\b(find|search|locate|select|open|inspect)\b/)&&match(q,/\b(engine|asset|fleet|tf[- ]?\d+)\b/))return explain('find',c);
 if(match(q,/\b(maintenance planning)\b/))return answer(overview.maintenance,'overview',[action('maintenance')]);
 if(match(q,/\b(mission control|home page|dashboard home)\b/))return answer(overview.mission,'overview',[action('mission')]);
 if(match(q,/\b(what can (i|you) do|this page|current page|where am i|how to use|help me|guide)\b/))return explain('overview',c);
 return answer('I’m not sure which AERON feature you mean. Ask about the current page, finding assets, review capacity, sensor playback, SHAP or reports. For engineering questions, use Engineering Copilot.',null,[action('copilot')],'clarify');
}
export const MAX_GUIDE_TURNS=20;
export function appendGuideTurn(turns:GuideTurn[],question:string,c:GuideContext):GuideTurn[]{const q=question.trim().slice(0,500);if(!q)return turns;return [...turns,{question:q,answer:guideReply(q,c,turns.at(-1)),page:c.page}].slice(-MAX_GUIDE_TURNS);}
