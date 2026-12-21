from core import *
import control,independent,sweep_rescore,mechanism,sweep,tracks,stats
def run(w,stage):
    c=Setup(w)
    if stage=='main':
        sweep.run(c,1.)
        c.full=read(c.trace(1))
        control.run(c)
        sweep.run(c,0.)
        for tag in ('no_writeback','no_scaling','static_grid','sequence_unconstrained'):sweep.run(c,1.,tag)
        tracks.run(c)
        independent.run(c)
    elif stage=='sensitivity':
        for k in [.25,.5,.75,1.25,1.5,1.75,2.]:sweep.run(c,k)
    elif stage=='stats':
        stats.run(c)
        sweep_rescore.run(c)
    print('DONE',stage,w)
if __name__=='__main__':run(*sys.argv[1:])
