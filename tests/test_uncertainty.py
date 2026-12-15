import numpy as np
import pytest
from src.uncertainty.calibration import calibrate, intervals, quantile, METHODS

def test_quantile():
    assert quantile([1,2,3,4],.8)==4

@pytest.mark.parametrize('method',METHODS)
def test_bounds(method):
    x=np.array([0,50,175]*50); l=x.copy(); y=x+150
    a=calibrate(x,l,y,method,.9)
    p,lo,hi=intervals(x,l,a)
    assert np.all(lo>=0) and np.all(lo<=p) and np.all(p<=hi)
    assert hi[-1]>175

def test_invalid():
    with pytest.raises(ValueError): calibrate([1],[2],[float('nan')],'U0',.9)
