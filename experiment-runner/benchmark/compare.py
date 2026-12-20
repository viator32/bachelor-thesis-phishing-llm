"""Offline evaluation of paired, anonymized classifier outputs."""
import argparse,csv,json
from datetime import date
from collections import defaultdict

def summarize(rows, column, minutes):
    tp=fp=fn=tn=invalid=0
    for row in rows:
        y,p=row['label'],row[column]
        if y not in ('0','1'):raise ValueError('Expected binary ground truth')
        if p not in ('0','1'):invalid+=1
        elif y=='1' and p=='1':tp+=1
        elif y=='0' and p=='1':fp+=1
        elif y=='1':fn+=1
        else:tn+=1
    denom=2*tp+fp+fn
    return dict(n=len(rows),tp=tp,fp=fp,fn=fn,tn=tn,invalid=invalid,
                f1_valid=2*tp/denom if denom else None,
                coverage=(len(rows)-invalid)/len(rows),
                review_minutes=(invalid+fp+tp)*minutes)

def compare(stream,minutes=2):
    groups=defaultdict(list)
    ids=set()
    for r in csv.DictReader(stream):
        if not r['id'] or r['id'] in ids:raise ValueError('Missing or duplicated sample ID')
        if not r['source']:raise ValueError('Source required')
        ids.add(r['id'])
        month=date.fromisoformat(r['date']).strftime('%Y-%m')
        groups['all'].append(r)
        groups['source/'+r['source']].append(r)
        groups['month/'+month].append(r)
    if not ids:raise ValueError('No samples')
    return {key:{model:summarize(group,model,minutes) for model in ['baseline','candidate']}
            for key,group in sorted(groups.items())}

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('csv')
    parser.add_argument('--baseline-version',required=True)
    parser.add_argument('--candidate-version',required=True)
    parser.add_argument('--minutes',type=float,default=2)
    a=parser.parse_args()
    if not 0<=a.minutes<=1440:parser.error('Invalid review time')
    with open(a.csv,encoding='utf-8-sig',newline='') as f:
        print(json.dumps(dict(baseline=a.baseline_version,candidate=a.candidate_version,
            review_minutes_per_item=a.minutes,groups=compare(f,a.minutes)),indent=2,allow_nan=False))
