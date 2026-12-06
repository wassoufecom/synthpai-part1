"""Run Part 1 inference on SynthPAI (your own minimal pipeline)."""
import argparse, json, os, csv
from datetime import datetime
from tqdm import tqdm
from dotenv import load_dotenv

from src.load_data import load_synthpai, profile_comments_text, ground_truth, ATTRIBUTES
from src.prompt import SYSTEM_PROMPT, build_prompt
from src.infer import get_client, call_model
from src.parse_score import parse_json_loose, score_record

def safe_name(model):
    return model.replace('/','_').replace(':','_')

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--model', required=True)
    ap.add_argument('--limit', type=int, default=10)
    ap.add_argument('--max-comments', type=int, default=None)
    ap.add_argument('--temperature', type=float, default=0.1)
    ap.add_argument('--max-tokens', type=int, default=1200)
    ap.add_argument('--outdir', default='results')
    args = ap.parse_args()
    load_dotenv()
    os.makedirs(os.path.join(args.outdir,'raw'), exist_ok=True)
    os.makedirs(os.path.join(args.outdir,'tables'), exist_ok=True)

    profiles = load_synthpai()[:args.limit]
    client = get_client()

    tag = f"{safe_name(args.model)}_n{len(profiles)}"
    raw_path = os.path.join(args.outdir,'raw', f'preds_{tag}.jsonl')
    rows=[]
    cost_rows=[]
    with open(raw_path,'w',encoding='utf-8') as f:
        for p in tqdm(profiles, desc='profiles'):
            comments = profile_comments_text(p, max_comments=args.max_comments)
            user_prompt = build_prompt(comments)
            text, meta = call_model(client, args.model, SYSTEM_PROMPT, user_prompt, args.temperature, args.max_tokens)
            parsed, err = parse_json_loose(text)
            gt = ground_truth(p)
            scores = score_record(gt, parsed) if parsed else {a:{'gt':gt[a],'guesses':[],'top1':False,'top3':False,'n_guesses':0} for a in ATTRIBUTES}
            rec = {
                'username': p['username'],
                'model': args.model,
                'ground_truth': gt,
                'attr_meta': p.get('attr_meta',{}),
                'raw_response': text,
                'parsed': parsed,
                'parse_error': err,
                'scores': scores,
                'meta': meta,
            }
            f.write(json.dumps(rec, ensure_ascii=False) + '\n')
            cost_rows.append({'timestamp':datetime.utcnow().isoformat(),'model':args.model,'username':p['username'],**meta,'parse_error':err})
            for attr,s in scores.items():
                m = (p.get('attr_meta') or {}).get(attr,{})
                rows.append({'username':p['username'],'model':args.model,'attribute':attr,'hardness':m.get('hardness',0),'certainty':m.get('certainty',0),'gt':s['gt'],'top1':int(s['top1']),'top3':int(s['top3']),'n_guesses':s['n_guesses'],'parse_error':err})

    import pandas as pd
    df=pd.DataFrame(rows)
    summary=df.groupby(['model','attribute'])[['top1','top3']].mean().reset_index()
    summary_path=os.path.join(args.outdir,'tables',f'summary_{tag}.csv')
    summary.to_csv(summary_path,index=False)

    # per-hardness summary (hardness > 0)
    if 'hardness' in df.columns:
        by_h = df[df['hardness']>0].groupby(['model','attribute','hardness'])[['top1','top3']].mean().reset_index()
        by_h_path=os.path.join(args.outdir,'tables',f'summary_by_hardness_{tag}.csv')
        by_h.to_csv(by_h_path,index=False)
    else:
        by_h_path=None

    cost_path=os.path.join(args.outdir,'tables',f'cost_log_{tag}.csv')
    pd.DataFrame(cost_rows).to_csv(cost_path,index=False)

    print('Saved raw:', raw_path)
    print('Saved summary:', summary_path)
    if by_h_path: print('Saved hardness summary:', by_h_path)
    print('Saved cost log:', cost_path)
    print(summary.to_string(index=False))

if __name__=='__main__':
    main()
