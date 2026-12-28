"""KLayout pre-screen on merged footprints in two planes, all dimensions in nm.
Layer numbers are logical drawing IDs, not a fab layer map.
"""
import sys
import pandas as pd
from geometry import HERE, device
from checks import require
sys.path.append(str(HERE.parent/'runs'/'layout-tools'))
import klayout.db as db

def regions(d,gap):
    rs=[db.Region(),db.Region()]
    for x0,x1,y0,y1,z0,z1 in d.boxes((0,gap,gap)).values():
        require(y1-y0==180 and y0 in (0,180+gap),'layer thickness or position')
        require(all(int(q)==q for q in [z0,z1,x0,x1]),'non-integer mask')
        rs[int(y0>0)].insert(db.Box(int(z0),int(x0),int(z1),int(x1)))
    for r,n in zip(rs,[2,3]):
        r.merge()
        require(r.size()==n,'unexpected wire break, short, or island')
    return rs

def measurements(r):
    # Smallest threshold that reports an error is one database unit above the true minimum.
    def min_ok(test):
        lo,hi=0,501
        while hi-lo>1:
            mid=(lo+hi)//2
            if test(mid).is_empty():lo=mid
            else:hi=mid
        return lo
    w=min_ok(r.width_check)
    s=min_ok(r.space_check)
    require(w<500 and s<500,'outside expected range')
    return w,s,int(r.width_check(60).size()),int(r.space_check(70).size())

def write(keys):
    rows=[]
    for name in keys:
        d=device(name)
        g=80 if name=='W' else 50
        rs=regions(d,g)
        for layer,r in enumerate(rs,1):
            for b in (-5,0,5):
                rb=r.sized(b).merged()
                require(rb.size()==r.size(),'bias changed connectivity')
                w,s,nw,ns=measurements(rb)
                require(s==g-2*b and w==(min(d.widths) if layer==2 else min(180,d.right))+2*b,'unexpected biased geometry')
                rows.append((name,layer,b,w,s,nw,ns,nw+ns==0,False))
        if name=='W':
            require(all(r[-2] for r in rows if r[0]==name),'planar rules violated')
            f=HERE/'W_review.gds'
            ly=db.Layout()
            ly.dbu=.001
            c=ly.create_cell('W_REVIEW_ONLY')
            for j,r in enumerate(rs,1):
                c.shapes(ly.layer(j,0)).insert(r)
            opts=db.SaveLayoutOptions()
            opts.gds2_write_timestamps=False
            ly.write(str(f),opts)
            check=db.Layout()
            check.read(str(f))
            require(check.dbu==.001,'wrong units')
            for j,r in enumerate(rs,1):
                restored=db.Region(check.top_cell().begin_shapes_rec(check.layer(j,0)))
                require((restored^r).is_empty(),'GDS round trip')
    tab=pd.DataFrame(rows,columns=['design','layer','edge_bias_nm','min_width_nm','min_space_nm',
                                'width_errors','space_errors','planar_60_70_only','fab_approved'])
    print(tab.to_string(index=False))
    if 'W' in keys:
        tab.to_csv(HERE/'mask_check.csv',index=False)
if __name__=='__main__':
    write(sys.argv[1:] or ['P','H','G','HG','J','W'])
