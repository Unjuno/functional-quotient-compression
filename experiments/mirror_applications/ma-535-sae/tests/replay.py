# Post hoc replay, unchanged fit. Measure seen error, largest unseen coefficient and error concentration.
import bench,inspect
src=inspect.getsource(bench.run).replace('        times = []','''        if m=='mirror':
            train=(delta(z,d,code(m,p,tr))-y).square().mean()/y.square().mean()
            e=(pred-target).square().sum((1,2))
            yield seed,float(train.detach()),float(code(mode,pars,te).abs().max()),float(e.max()/e.sum())
        continue
        times = []''')
exec(src,vars(bench))
for s in [535011,535012,535013]:print(*bench.run(s,'aligned'))
