"""Prints the last decisions before each death:   python lab/dev/scroll_sim.py harness 1 40 > a.log; python lab/dev/scroll_deaths.py a.log 6"""
import sys
L=open(sys.argv[1]).read().split('\n'); prev='0'; n=int(sys.argv[2]) if len(sys.argv)>2 else 5
for i,l in enumerate(L[1:],1):
    f=l.split()
    if len(f)>6 and f[5]!=prev and f[0].isdigit():
        prev=f[5]; print(*[q[:300] for q in L[i-n:i+1]],sep='\n'); print()
