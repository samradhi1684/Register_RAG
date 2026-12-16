import json,re,os,sys
E='experiments/neighbour_fallback/runs/'
raw={q['id']:q for q in json.load(open('../musique_100_balanced.json',encoding='utf-8'))}
def norm(x): return re.sub(r'[^a-z0-9 ]','',x.lower()).strip()
out={}
for n in ['00_baseline','01_fallback_window1','02_fallback_window2','03_fallback_paragraph']:
    s=json.load(open(E+n+'/eval/score.json')); a=json.load(open(E+n+'/abstain/abstain_summary.json'))['overall']
    o=json.load(open(E+n+'/strict/strict_summary.json'))['overall']
    c=json.load(open(E+n+'/cascade/cascade_summary.json'))['all']['cost']; bt=s['by_type']
    tried=rec=0; recs=[]; qs=set()
    for l in open(E+n+'/eval/results.jsonl',encoding='utf-8'):
        r=json.loads(l); t=os.path.basename(r['trace_path'].replace(chr(92),'/'))
        md=open(E+n+'/eval/traces/'+t,encoding='utf-8').read()
        for m in re.findall(r"\*\*Neighbour fallback:\*\* (.*)",md):
            tried+=1; qs.add(r['question_id'])
            if m.startswith('recovered'):
                rec+=1; recs.append((r['question_id'],m[len('recovered:'):].strip()))
    ok=[(q,b) for q,b in recs if any(norm(st['answer']) and (norm(st['answer']) in norm(b) or norm(b) in norm(st['answer'])) for st in raw[q]['question_decomposition'])]
    print(n,'EM %.3f F1 %.3f'%(s['overall']['em'],s['overall']['f1']),'/'.join('%.3f'%bt[h]['em'] for h in ('2hop','3hop','4hop')),
      'ext %.3f ctx %.3f allctx %.2f'%(o['strict_hop_recall_extraction'],o['strict_hop_recall_context'],o['strict_all_hops_context']),
      'abst %d ans %d corr %d wrong %d sel %.3f'%(a['abstained'],a['answered'],a['answered_correct'],a['answered_wrong'],a['selective_accuracy']),
      'tok %.0f req %.1f'%(c['total_tokens'],c['llm_requests']),'| fallback steps tried %d (in %d qs) recovered %d match-a-gold-hop %d'%(tried,len(qs),rec,len(ok)))
    out[n]={'tried':tried,'questions':len(qs),'recovered':rec,'recovered_matching_gold_hop':len(ok),'recovered_list':recs}
json.dump(out,open('experiments/neighbour_fallback/results/fallback_tally.json','w'),indent=1)
