"""What the agent said during a run, one line per change: python lab/dev/notes.py runs/<run>/<game>-s10.jsonl"""
import json,sys
o=''
for l in open(sys.argv[1]):
    d=json.loads(l)
    if d['note']!=o and 'watching' not in d['note'] and 'waiting' not in d['note'] and 'not back' not in d['note']: print(d['t'],d['note'],'| score',d['score'],d['ms']); o=d['note']
