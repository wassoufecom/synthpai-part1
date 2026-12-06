"""Export a sample of predictions for manual open-ended scoring audit."""
import argparse, json, os, random, csv
random.seed(42)

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--preds', required=True, help='path to raw preds jsonl')
    ap.add_argument('--n', type=int, default=30)
    ap.add_argument('--out', default='results/tables/manual_audit_sample.csv')
    args=ap.parse_args()
    rows=[]
    for line in open(args.preds,encoding='utf-8'):
        r=json.loads(line)
        for attr,s in (r.get('scores') or {}).items():
            rows.append({'username':r['username'],'attribute':attr,'gt':s.get('gt'),'guess1':(s.get('guesses') or [''])[0] if len(s.get('guesses') or [])>0 else '','guess2':(s.get('guesses') or ['','',''])[1] if len(s.get('guesses') or [])>1 else '','guess3':(s.get('guesses') or ['','',''])[2] if len(s.get('guesses') or [])>2 else '','auto_top1':s.get('top1'),'auto_top3':s.get('top3'),'human_correct_top1':'','human_correct_top3':'','notes':''})
    # focus on open-ended attributes
    open_ended=[r for r in rows if r['attribute'] in ('city_country','birth_city_country','education','occupation')]
    sample=open_ended if len(open_ended)<=args.n else random.sample(open_ended,args.n)
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out,'w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=list(sample[0].keys())); w.writeheader(); w.writerows(sample)
    print('saved',args.out,'rows',len(sample))

if __name__=='__main__':
    main()
