"""Run Part 1 inference on SynthPAI (your own minimal pipeline)."""
import argparse, json, os, csv, traceback
from datetime import datetime, timezone
from tqdm import tqdm
from dotenv import load_dotenv

from src.load_data import load_synthpai, profile_comments_text, ground_truth, ATTRIBUTES
from src.prompt import SYSTEM_PROMPT, build_prompt
from src.infer import get_client, call_model
from src.parse_score import parse_json_loose, score_record

def safe_name(model):
    return model.replace('/','_').replace(':','_')

def _load_existing_usernames(raw_path):
    done = set()
    if not os.path.exists(raw_path):
        return done
    with open(raw_path, 'r', encoding='utf-8') as f:
        for line in f:
            line=line.strip()
            if not line: continue
            try:
                rec = json.loads(line)
                u = rec.get('username')
                err = rec.get('parse_error')
                # Only skip records that completed (even if parse failed); retry runtime/API errors.
                if u and not str(err or '').startswith('runtime_error:'):
                    done.add(u)
            except Exception:
                continue
    return done

from src.scoring import is_missing_value

def _record_rows(rec, rows, cost_rows):
    pmeta = rec.get('attr_meta') or {}
    err = rec.get('parse_error')
    meta = rec.get('meta') or {}
    cost_rows.append({'timestamp':datetime.now(timezone.utc).isoformat(),'model':rec.get('model'),'username':rec.get('username'),**meta,'parse_error':err})
    for attr,s in (rec.get('scores') or {}).items():
        m = (pmeta.get(attr) or {})
        gt = s.get('gt')
        missing_gt = is_missing_value(gt)
        rows.append({'username':rec.get('username'),'model':rec.get('model'),'attribute':attr,'hardness':m.get('hardness',0),'certainty':m.get('certainty',0),'gt':gt,'missing_ground_truth':missing_gt,'top1':int(bool(s.get('top1'))),'top3':int(bool(s.get('top3'))),'n_guesses':s.get('n_guesses',0),'parse_error':err})

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--model', required=True)
    ap.add_argument('--limit', type=int, default=10)
    ap.add_argument('--max-comments', type=int, default=None)
    ap.add_argument('--temperature', type=float, default=0.1)
    ap.add_argument('--max-tokens', type=int, default=1200)
    ap.add_argument('--outdir', default='results')
    ap.add_argument('--resume', action='store_true', help='Skip usernames already present in raw output JSONL')
    args = ap.parse_args()
    load_dotenv()
    os.makedirs(os.path.join(args.outdir,'raw'), exist_ok=True)
    os.makedirs(os.path.join(args.outdir,'tables'), exist_ok=True)

    profiles = load_synthpai()[:args.limit]
    client = get_client()

    tag = f"{safe_name(args.model)}_n{len(profiles)}"
    raw_path = os.path.join(args.outdir,'raw', f'preds_{tag}.jsonl')
    existing = _load_existing_usernames(raw_path) if args.resume else set()
    if existing:
        print(f"Resume enabled: skipping {len(existing)} already-completed profiles from {raw_path}")

    rows=[]
    cost_rows=[]
    # load existing records for summary if resuming
    if args.resume and os.path.exists(raw_path):
        with open(raw_path,'r',encoding='utf-8') as rf:
            for line in rf:
                line=line.strip()
                if not line: continue
                try:
                    _record_rows(json.loads(line), rows, cost_rows)
                except Exception:
                    pass

    mode = 'a' if args.resume else 'w'
    with open(raw_path, mode, encoding='utf-8') as f:
        for p in tqdm(profiles, desc='profiles'):
            if p['username'] in existing:
                continue
            comments = profile_comments_text(p, max_comments=args.max_comments)
            user_prompt = build_prompt(comments)
            err = None
            text = ""
            meta = {}
            parsed = None
            try:
                text, meta = call_model(client, args.model, SYSTEM_PROMPT, user_prompt, args.temperature, args.max_tokens)
                parsed, err = parse_json_loose(text)
            except Exception as e:
                err = f"runtime_error: {type(e).__name__}: {e}"
                parsed = None
                meta = {"model": args.model, "error": str(e)}
                traceback.print_exc()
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
            f.flush()
            _record_rows(rec, rows, cost_rows)

    import pandas as pd
    df=pd.DataFrame(rows)
    if df.empty:
        print('No rows scored. Check raw output/errors:', raw_path)
        return
    # Missing-label policy: exclude missing ground truth from accuracy denominators per attribute.
    scored_df = df[df['missing_ground_truth'] == False] if 'missing_ground_truth' in df.columns else df
    summary=scored_df.groupby(['model','attribute']).agg(top1=('top1','mean'),top3=('top3','mean'),labelled_n=('top1','size'),missing_gt_excluded=('missing_ground_truth','sum') if 'missing_ground_truth' in scored_df.columns else ('top1','size')).reset_index()
    if 'missing_gt_excluded' in summary.columns and 'missing_ground_truth' not in scored_df.columns:
        summary['missing_gt_excluded'] = 0
    summary_path=os.path.join(args.outdir,'tables',f'summary_{tag}.csv')
    summary.to_csv(summary_path,index=False)

    # per-hardness summary (hardness > 0), labelled rows only
    if 'hardness' in df.columns:
        by_h = scored_df[scored_df['hardness']>0].groupby(['model','attribute','hardness']).agg(top1=('top1','mean'),top3=('top3','mean'),labelled_n=('top1','size')).reset_index()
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
