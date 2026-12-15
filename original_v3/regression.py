"""Compare v2 and v3 candidate snapshots. Stable keys, coordinates and quantities.
Usage: python regression.py V2.json V3.json report.csv"""
import csv,json,sys
from pathlib import Path

def check(before,after):
    assert set(before)==set(after), 'drawing IDs changed'
    rows=[]
    for code,gs in before.items():
        old={g['key']:g for g in gs};new={g['key']:g for g in after[code]}
        missing=set(old)-set(new); added=set(new)-set(old)
        def signature(g): return (g['qty'],g['dim'],tuple(tuple(round(v,6) for v in a) for a in g['items']))
        altered=[k for k in old.keys()&new.keys() if signature(old[k])!=signature(new[k])]
        valid=missing <= {'rim','edge'} and all(k.startswith('edge_protrusion') for k in added) and not altered and len([g for g in new.values() if g['key']=='body'])==1
        if 'rim' in missing:valid=valid and old['rim']['items']==old['body']['items']
        if 'edge' in missing:valid=valid and sum(len(new[k]['items']) for k in added)>=2
        old_positions=sum(len(old[k]['items']) for k in old.keys()&new.keys()); new_positions=sum(len(new[k]['items']) for k in added)
        rows.append([code,len(gs),len(new),old_positions,','.join(sorted(missing)),new_positions,','.join(altered),valid])
    return rows
if __name__=='__main__':
    a,b,out=sys.argv[1:];rows=check(json.loads(Path(a).read_text()),json.loads(Path(b).read_text()))
    with open(out,'w',encoding='utf-8-sig',newline='') as f:
        w=csv.writer(f);w.writerow(['도면번호','v2 유형','v3 유형','유지 위치 수','비고로 이동한 유형','신규 측면 위치','변경된 기존 유형','통과']);w.writerows(rows)
    assert all(r[-1] for r in rows), 'unexpected regression'
    print('PASS',len(rows),'drawings;',sum(r[3] for r in rows),'preserved positions;',sum(r[5] for r in rows),'new edge candidates')
