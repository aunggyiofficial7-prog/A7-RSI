import math
from learner import online, fit_slow
from verify import compare

def test():
    cfg = {"mode":"gated","theta":[6,6,-6,0],"slow":[0,0]}
    xs = [(0,0)]*8
    observed=[]
    def evidence(i,p):
        observed.append((i,p))
        return (100,True)
    trace=list(online(cfg,xs,evidence))
    assert observed[0]==(0,0.)
    assert math.isclose(trace[0][1],.75)
    assert all(abs(step)<=.75000000001 and abs(state)<=4 for _,step,state,_,_ in trace)
    assert list(online(cfg,xs,lambda i,p:(100,True)))==trace
    low = list(online({**cfg,"theta":[6,6,6,0]},xs,lambda i,p:(100,False)))
    assert all(g<.1 for _,_,_,g,_ in low)
    fixed=list(online({**cfg,"mode":"slow"},xs,evidence))
    assert fixed==[(0.,0.,0.,1.,False)]*8
    assert fit_slow([(0,"dummy",0,[(1,0,999,2,True),(0,1,-999,3,True)])])==[2,3]
    assert compare([1.]*6,[.8]*6)["ci95_pct"][0]>19.
    print("8 dummy checks passed (chronology, caps, reset, gate, slow, clean-target exclusion, CI).")
if __name__=="__main__": test()
