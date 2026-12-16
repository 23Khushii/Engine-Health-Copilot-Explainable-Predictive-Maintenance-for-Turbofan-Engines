import test from 'node:test';
import assert from 'node:assert/strict';
import {channels,sensorMeta,parseSensors,sensorSeries,sensorCsv} from '../.test-build/sensors.js';
import {reviewGroups} from '../.test-build/maintenance.js';
function fixture(n=12){return {dataset:'FD001',split:'test',research_only:true,engine_id:38,observations:n,channels:[...channels],history:Array.from({length:n},(_,i)=>({cycle:i+1,...Object.fromEntries(channels.map((c,j)=>[c,i+j]))}))}}
test('21 unique ordered physical channels',()=>{assert.equal(sensorMeta.length,21);assert.equal(new Set(sensorMeta.map(s=>s[1])).size,21);assert.equal(sensorMeta[3][1],'T50')});
test('validate raw observations',()=>assert.equal(parseSensors(fixture(),38,12).history.length,12));
for(const [label,change] of [['wrong asset',f=>f.engine_id=1],['wrong subset',f=>f.dataset='FD002'],['wrong split',f=>f.split='train'],['missing disclaimer',f=>f.research_only=false],['wrong count',f=>f.observations=13],['gap',f=>f.history[1].cycle=4],['missing measurement',f=>delete f.history[0].sensor_4],['nonfinite',f=>f.history[0].sensor_4=NaN],['wrong channel order',f=>f.channels.reverse()],['truncated history',f=>f.history.pop()]])test('reject '+label,()=>{const f=fixture();change(f);assert.throws(()=>parseSensors(f,38,12))});
test('trailing mean and prefix invariance',()=>{const rows=fixture().history;assert.equal(sensorSeries(rows,'sensor_1','rolling')[11],6.5);assert.deepEqual(sensorSeries(rows.slice(0,5),'sensor_1','rolling'),sensorSeries(rows,'sensor_1','rolling').slice(0,5))});
test('initial deviation',()=>assert.deepEqual(sensorSeries(fixture(3).history,'sensor_4','deviation'),[0,1,2]));
test('raw unmodified and constant channel',()=>{const rows=fixture(2).history;rows[0].sensor_4=rows[1].sensor_4=8;assert.deepEqual(sensorSeries(rows,'sensor_4','raw'),[8,8]);assert.deepEqual(sensorSeries(rows,'sensor_4','deviation'),[0,0])});
test('unknown channel rejected',()=>assert.throws(()=>sensorSeries(fixture().history,'x','raw')));
test('replay csv exports visible prefix with 22 columns',()=>{const s=sensorCsv(fixture().history.slice(0,2)).split('\r\n');assert.equal(s.length,3);assert.equal(s[0].split(',').length,22)});
test('urgent outside capacity independent of selection',()=>{const rows=[{engine_id:1,Selected_For_Review:true,Maintenance_Priority:'Monitor',Persistent_Alert:false},{engine_id:2,Selected_For_Review:false,Maintenance_Priority:'Urgent',Persistent_Alert:true}];const g=reviewGroups(rows);assert.deepEqual(g.selected.map(e=>e.engine_id),[1]);assert.deepEqual(g.unselectedUrgent.map(e=>e.engine_id),[2]);assert.deepEqual(g.anomalies.map(e=>e.engine_id),[2])});
