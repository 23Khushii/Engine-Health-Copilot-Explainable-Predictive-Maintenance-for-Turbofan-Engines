import test from 'node:test';
import assert from 'node:assert/strict';
import {parseAssessment,parseSnapshot,parseExplanation,topAttributions,historyCsv} from '../.test-build/engine.js';
function a(cycle=1){return {engine_id:81,cycle,XGBoost_RUL:4,LSTM_RUL:4,Ensemble_RUL:4,Model_Disagreement:0,Target_Coverage:.9,RUL_Lower:0,RUL_Upper:12,Interval_Width:12,Anomaly_Score:.6,Anomaly_Threshold:.5,RUL_Health:2,Anomaly_Health:80,Conservative_Health:0,Health_Index:2,Risk_10:80,Risk_25:100,Risk_50:100,Is_Anomalous:true,Persistent_Alert:true,Health_Status:'Critical',Health_Configuration:'H6',Risk_Method:'R2',Risk_Category_10:'Critical',Risk_Category_25:'Critical',Risk_Category_50:'Critical'}}
function h(){return {engine_id:81,observations:2,history:[a(1),a(2)]}}
function exp(){return {assessment:a(2),xgboost:{engine_id:81,cycle:2,Base_RUL:10,Raw_RUL:4,Reconstructed_RUL:4,Predicted_RUL:4,Clipping_Adjustment:0},hybrid:{engine_id:81,cycle:2,Weighted_XGB_Baseline:5.5,Weighted_XGB_Clipping:0,Weighted_LSTM_Output:1.8,Hybrid_RUL:4,Reconstructed_Hybrid:4},feature_shap:{sensor_4:-5,sensor_4_rolling_mean:-1},weighted_feature_shap:{sensor_4:-2.75,sensor_4_rolling_mean:-.55},feature_values:{sensor_4:1,sensor_4_rolling_mean:2},sensor_shap:{sensor_4:-6},limitation:'XGBoost only'}}
test('valid assessment and full history',()=>assert.equal(parseSnapshot(a(2),h(),81).history.length,2));
for(const [key,value] of [['engine_id',2],['cycle',0],['Ensemble_RUL',5],['RUL_Lower',6],['Interval_Width',10],['Model_Disagreement',1],['Health_Status','Healthy'],['Risk_10',101],['Risk_Category_25','Low'],['Persistent_Alert','yes'],['Is_Anomalous',false],['Health_Index',NaN],['Target_Coverage',.8]])test(`reject ${key}`,()=>assert.throws(()=>parseAssessment({...a(),[key]:value},81)));
test('reject history gaps',()=>{const x=h();x.history[1].cycle=3;assert.throws(()=>parseSnapshot(a(3),x,81))});
test('reject latest mismatch',()=>assert.throws(()=>parseSnapshot({...a(2),Health_Index:3},h(),81)));
test('reject wrong history count',()=>assert.throws(()=>parseSnapshot(a(2),{...h(),observations:3},81)));
test('valid full explanation',()=>assert.equal(parseExplanation(exp(),a(2)).hybrid.Hybrid_RUL,4));
for(const [name,mutate] of [['raw sum',e=>e.xgboost.Raw_RUL=5],['weighted sum',e=>e.weighted_feature_shap.sensor_4=0],['sensor group',e=>e.sensor_shap.sensor_4=0],['wrong engine',e=>e.hybrid.engine_id=3],['nonfinite',e=>e.feature_values.sensor_4=Infinity],['missing limitation',e=>e.limitation=''],['wrong hybrid',e=>e.hybrid.Hybrid_RUL=5]])test(`reject ${name}`,()=>{const e=exp();mutate(e);assert.throws(()=>parseExplanation(e,a(2)))});
test('top magnitude sorted',()=>assert.deepEqual(topAttributions({a:1,b:-4,c:2},2),[['b',-4],['c',2]]));
test('history CSV has 27 fields and ordered rows',()=>{const lines=historyCsv([a(1),a(2)]).split('\r\n');assert.equal(lines.length,3);assert.equal(lines[0].split(',').length,27);assert.match(lines[2],/^81,2,/)});
