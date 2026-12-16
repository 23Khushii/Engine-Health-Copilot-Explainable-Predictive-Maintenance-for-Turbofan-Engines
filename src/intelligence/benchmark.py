import time
from .engine import HealthIntelligenceEngine
from src.preprocessing.data_loader import load_dataset

def main():
    history=load_dataset('FD001','test'); engine=HealthIntelligenceEngine()
    for label in ('cold','warm'):
        start=time.perf_counter(); fleet=engine.assess_fleet(history,capacity=20)
        print(label, fleet.shape, 'seconds:', round(time.perf_counter()-start,3))
    print(engine.get_fleet_summary(fleet))
    print('Explanation:',engine.explain_engine(history,int(fleet.engine_id.iloc[0]))['hybrid'])

if __name__=='__main__': main()
