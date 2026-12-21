"""Join shared baselines once, keeping both generations of the physics head."""
from pathlib import Path
import pandas as pd

def combine(v2,v3):
    a,b=pd.read_csv(v2),pd.read_csv(v3)
    keys=['well','seed','model']
    common=lambda df,name: df[df.model!=name].sort_values(keys).reset_index(drop=True)
    pd.testing.assert_frame_equal(common(a,'PhysDrill-v2'),common(b,'PhysDrill-v3'))
    out=pd.concat([a,b[b.model=='PhysDrill-v3']],ignore_index=True).sort_values(keys)
    assert len(out)==270 and not out.duplicated(keys).any() and out.model.nunique()==15
    return out

if __name__=='__main__':
    d=Path(__file__).resolve().parents[1]
    dst=d/'output'
    dst.mkdir(exist_ok=True)
    combine(d/'results/v2_test_matrix.csv',d/'results/v3_nonlinear/test_matrix.csv').to_csv(dst/'comparison_15.csv',index=False)
