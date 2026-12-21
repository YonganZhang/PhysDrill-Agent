from pathlib import Path
import pandas as pd,numpy as np
from aggregate import *
from geometry import measure
def predict():
    validation()
    aggregate()
    lst=[]
    for w in WELLS:
        for model in (V2,V3):
            if model==V2:data=pd.read_csv(BASE/w/'predictions.csv.gz')
            else:data=pd.read_csv(D/w/'predictions.csv.gz')
            for s,z in data[data.model==model].groupby('seed'):
                a=z.prediction_mph
                lst.append(dict(well=w,model=model,seed=s,n=len(a),q99=a.quantile(.99),max_rop=a.max(),observed_max=z.rop_mph.max(),
                    above_observed_max_n=(a>z.rop_mph.max()).sum(),p99_abs_error=(a-z.rop_mph).abs().quantile(.99)))
    pd.DataFrame(lst).to_csv(D/'tails.csv',index=False)
    print('PREDICTION_COMPLETE')
if __name__=='__main__':predict()
