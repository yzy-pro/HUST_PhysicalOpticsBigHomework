"""Dedicated MODE caches. Existing mode libraries stay unchanged."""
import sys
from itertools import product
import sections
from geometry import HERE

# Stairs are upper right width, height, upper left width and lower right width.
# Non-zero outer changes >= 20 nm for the wider-slot design.
WIDE = [(150,180,180,180), (120,180,180,180), (90,180,180,180),
        (120,180,180,160), (90,180,180,160), (90,180,200,160),
        (90,180,200,180), (90,180,180,150), (90,180,200,150)]
CORES = list(product([200,210,220,230,240],[140,150,160]))
MIX = [(145,180,180,180), (110,180,180,180), (80,180,180,180),
       (145,180,180,170), (110,180,180,170), (80,180,180,160),
       (110,180,180,160), (80,180,180,150), (80,180,180,155)]
PAIRS = [(240,145),(235,155)]
def spec(kind):
    if kind=='wide':
        return WIDE,CORES,80,600
    if kind=='mix':
        return MIX,PAIRS,50,540
    raise ValueError(kind)
def points(g):
    for h,x,y in [(0,g,g),(-2,g,g+2),(2,g+2,g),(2,g,g-2),(-2,g-2,g),
                  (0,g-5,g),(0,g+5,g),(0,g,g-5),(0,g,g+5)]:
        if g==50 and min(x,y)<50: continue
        for w in (1530,1565,1550):
            yield (h,x,y,w)
def path(kind,pt,step=4):
    return sections.CACHE/'process'/kind/sections.filename(pt,step).name
def generate(kind):
    stairs,cores,g,grid=spec(kind)
    sections.GRID=grid
    sections.generate([(path(kind,pt),pt) for pt in points(g)],stairs,cores)
if __name__=='__main__':
    for name in sys.argv[1:]:
        generate(name)
