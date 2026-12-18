#!/usr/bin/env python3
"""Run the original 90-item Effect(o) verb-only prompt against four IU REALLMS models.

Run from connotation-llm project root. Requires REALLMS_API_KEY in environment.
Original prompt read verbatim from prompts/effect_o_zero_shot.txt.
Human labels are never sent to the models.
"""
import argparse, csv, datetime as dt, json, os, re, time, urllib.request, urllib.error
from pathlib import Path

MODELS = ['gemma-4-31B-it','glm-5.3-flash','gpt-oss-120b','qwen3.8-27b']
FIELDS = ['timestamp_utc','model_requested','item_id','verb','prediction','status','raw_content','finish_reason','input_tokens','output_tokens','max_tokens','temperature','elapsed_seconds','error']
URL = 'https://reallms.rescloud.iu.edu/direct/v1/chat/completions'

def label(s):
    if not isinstance(s,str): return ''
    m = re.fullmatch(r'\s*(Positive|Neutral|Negative)\s*[.!]?\s*',s,re.I)
    return m.group(1).capitalize() if m else ''

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--input',default='data/processed/effect_o_pilot.csv')
    p.add_argument('--prompt',default='prompts/effect_o_zero_shot.txt')
    p.add_argument('--output',default='data/processed/reallms_verb_predictions.csv')
    p.add_argument('--limit',type=int)
    p.add_argument('--max-tokens',type=int,default=512)
    p.add_argument('--model',action='append',dest='models')
    p.add_argument('--dry-run',action='store_true')
    args=p.parse_args()
    with open(args.input,encoding='utf-8-sig',newline='') as f: rows=list(csv.DictReader(f))
    if not rows or not {'verb','human_label','human_score'}.issubset(rows[0]): raise ValueError('Expected verb, human_label, human_score columns')
    if len(rows)!=90: print(f'WARNING: expected 90 rows; found {len(rows)}')
    if len({r['verb'] for r in rows})!=len(rows): raise ValueError('Duplicate verbs')
    template=Path(args.prompt).read_text(encoding='utf-8')
    if '{verb}' not in template: raise ValueError('Prompt must contain {verb}')
    if args.limit is not None: rows=rows[:args.limit]
    models=args.models or MODELS
    if args.dry_run:
        print('Items:',len(rows),'Models:',models,'\nFirst prompt:\n',template.format(verb=rows[0]['verb']))
        return
    key=os.environ.get('REALLMS_API_KEY','').strip()
    if not key: p.error('Set REALLMS_API_KEY in this terminal first')
    out=Path(args.output);out.parent.mkdir(parents=True,exist_ok=True)
    done=set()
    if out.exists() and out.stat().st_size:
        with out.open(newline='',encoding='utf-8') as f:
            done={(r['model_requested'],r['item_id']) for r in csv.DictReader(f) if r['status']=='ok'}
    print(f'{len(rows)} verbs, {len(models)} models; {sum((m,r["verb"]) not in done for m in models for r in rows)} outstanding')
    for model in models:
        print('\nMODEL:',model,flush=True)
        for i,r in enumerate(rows,1):
            verb=r['verb']; identifier=verb
            if (model,identifier) in done: continue
            payload={'model':model,'messages':[{'role':'user','content':template.format(verb=verb)}], 'temperature':0,'max_tokens':args.max_tokens}
            result=dict(timestamp_utc=dt.datetime.now(dt.timezone.utc).isoformat(),model_requested=model,item_id=identifier,verb=verb,max_tokens=args.max_tokens,temperature=0)
            start=time.monotonic()
            try:
                req=urllib.request.Request(URL,data=json.dumps(payload).encode(),headers={'Authorization':'Bearer '+key,'Content-Type':'application/json'},method='POST')
                with urllib.request.urlopen(req,timeout=180) as res: data=json.load(res)
                choice=data['choices'][0]; msg=choice.get('message') or {}; content=msg.get('content')
                result.update(raw_content=content if isinstance(content,str) else json.dumps(content),prediction=label(content),finish_reason=choice.get('finish_reason',''),input_tokens=(data.get('usage') or {}).get('prompt_tokens',''),output_tokens=(data.get('usage') or {}).get('completion_tokens',''))
                result['status']='ok' if result['prediction'] else 'invalid_label'
            except Exception as e:
                result.update(status='request_error',error=str(e))
            result['elapsed_seconds']=round(time.monotonic()-start,2)
            fresh=not out.exists() or out.stat().st_size==0
            with out.open('a',encoding='utf-8',newline='') as f:
                writer=csv.DictWriter(f,fieldnames=FIELDS)
                if fresh:writer.writeheader()
                writer.writerow({k:result.get(k,'') for k in FIELDS})
            print(f' {i:02d}/{len(rows)} {verb}: {result["status"]} {result.get("prediction","")}',flush=True)
            time.sleep(1.0)
    print('\nSaved:',out)
if __name__=='__main__':main()
