"""Render complete per-case comparisons only after sealed generation and reference scoring."""
import hashlib,json,os,pathlib,html,urllib.request,urllib.parse
import boto3
from markdown_it import MarkdownIt
from tracking import Tracking
def main():
 root=pathlib.Path('/tmp/rag-eval');out=root/'report'
 protocol=json.loads((root/'protocol.json').read_text())
 assert (root/'predictions/prediction-seal.json').exists()
 scores=json.loads((out/'per-case.json').read_text())
 assert len(scores)==protocol['case_count']*len(protocol['configurations'])
 raw=(root/'sealed/dataset.json').read_bytes()
 assert hashlib.sha256(raw).hexdigest()==protocol['dataset_sha256']
 references={r['id']:r for r in json.loads(raw)['items']}
 predictions={}
 for file in (root/'predictions').glob('*.json'):
  if file.name=='prediction-seal.json':continue
  row=json.loads(file.read_text());predictions[(row['case_id'],row['configuration']['name'])]=row
 by_pair={(r['case_id'],r['configuration']):r for r in scores}
 cases=[]
 for id,reference in references.items():
  cases.append({'id':id,'question':reference['question'],'reference_answer':reference['gold_answer'],
   'reference_decision':reference['decision'],'required_points':reference['required_points'],
   'forbidden_points':reference['forbidden_points'],'must_use_pages':reference['must_use_pages'],
   'grade':reference['grade'],'tags':reference['tags'],
   'configurations':{c['name']:{'answer':predictions[(id,c['name'])].get('answer'),
     'outcome':predictions[(id,c['name'])]['outcome'],'score':by_pair[(id,c['name'])],
     'retrieved_chunk_ids':[x['chunk_id'] for x in predictions[(id,c['name'])]['ranking']]}
     for c in protocol['configurations']}})
 (out/'casebook.json').write_text(json.dumps(cases,indent=2,ensure_ascii=False))
 def strict(case):return sum(c['score']['metrics'].get('strict_pass_all_cases_lower_bound',0) for c in case['configurations'].values())
 def disagreement(case):
  vals=[c['score']['metrics'].get('strict_pass_all_cases_lower_bound',0) for c in case['configurations'].values()]
  return max(vals)-min(vals)
 ordered=sorted(cases,key=lambda c:(-strict(c),c['id']))
 selected=[]
 for case in ordered[:2]+ordered[-2:]+sorted(cases,key=lambda c:(-disagreement(c),c['id']))[:2]:
  if case['id'] not in {r['id'] for r in selected}:selected.append(case)
 lines=['','## Illustrative cases','',
 'These cases were selected after scoring by a fixed rule: two highest aggregate strict scores, two lowest, and two largest disagreements (deduplicated). The overall metrics still include every case. Full responses and every reference point are in casebook.json. Display excerpts below are capped at 1800 characters; evaluation used the full text.','']
 def quoted(text):
  return '\n'.join('> '+line for line in str(text)[:1800].splitlines())
 for case in selected:
  lines.extend(['### '+case['id'],'','**Question**',quoted(case['question']),'','**Reference answer**',quoted(case['reference_answer']),''])
  for name,row in case['configurations'].items():
   answer=row.get('answer') or {}
   lines.extend(['**'+name+'** — '+row['outcome']+', status '+str(answer.get('status','none')),
      quoted(answer.get('answer','No valid generated answer.')),
      'Judge strict pass (all-case lower bound): '+str(row['score']['metrics'].get('strict_pass_all_cases_lower_bound',0)),
      'Judge explanation: '+str(row['score'].get('judge',{}).get('reason',row['score'].get('judge_status'))),''])
 for filename,title in [('prediction-audit.json','Prediction integrity audit'),('judge-repeat-results.json','Judge repeatability')]:
  artifact=root/filename
  if artifact.exists():
   detail=json.loads(artifact.read_text())
   if filename=='judge-repeat-results.json':detail=detail['summary']
   lines.extend(['','## '+title,'','```json',json.dumps(detail,indent=2),'```',''])
 report=(out/'report.md').read_text()
 report+='\n'.join(lines)
 if (root/'diagnostic-review.md').exists():report+='\n\n'+(root/'diagnostic-review.md').read_text()
 report+='\n\n## Scope of this comparison\n\nOnly document/version filtering was evaluated. Gold product tags were used solely for scoring slices, never as trusted production metadata. The 57-case comparison evaluates a fixed single-search RAG path; it does not measure the agent\'s multi-round search policy on these cases.\n\nThe source is a native-text PDF with no embedded raster images; this evaluation does not qualify scanned-document OCR or image understanding.\n'
 (out/'report.md').write_text(report)
 rendered=MarkdownIt('commonmark',{'html':False}).enable('table').render(report)
 page='<!doctype html><html><head><meta charset="utf-8"><title>Held-out RAG evaluation</title><style>body{font:16px/1.6 system-ui,sans-serif;max-width:1200px;margin:40px auto;padding:0 24px;color:#182230}table{border-collapse:collapse;display:block;overflow:auto}td,th{border:1px solid #ccd3dc;padding:8px;text-align:left}th{background:#edf2f7}pre{white-space:pre-wrap;overflow-wrap:anywhere;background:#f5f7fa;padding:16px}blockquote{border-left:3px solid #9aafc7;padding-left:14px;margin-left:0}h1,h2,h3{line-height:1.2}</style></head><body>'+rendered+'</body></html>'
 (out/'report.html').write_text(page)
 s=boto3.client('s3',endpoint_url=os.environ['S3_ENDPOINT'],region_name='us-east-1')
 for name in ['casebook.json','report.md','report.html']:
  s.upload_file(str(out/name),'rag-artifacts',protocol['storage_prefix']+'/report/'+name)
 tracker=Tracking(os.environ['MLFLOW_TRACKING_URI'])
 runs=json.loads((root/'mlflow-runs.json').read_text())['runs']
 for run_id in runs.values():
  run=tracker.request('/api/2.0/mlflow/runs/get?'+urllib.parse.urlencode({'run_id':run_id}))['run']
  uri=run['info']['artifact_uri'];assert uri.startswith('mlflow-artifacts:/')
  folder=uri[len('mlflow-artifacts:/'):].strip('/')
  for name,mime in [('report.md','text/markdown'),('report.html','text/html'),('casebook.json','application/json')]:
   request=urllib.request.Request(tracker.uri+'/api/2.0/mlflow-artifacts/artifacts/'+folder+'/'+name,
    data=(out/name).read_bytes(),headers={'Authorization':'Bearer '+tracker.token,'X-MLFLOW-WORKSPACE':tracker.workspace,'Content-Type':mime},method='PUT')
   with urllib.request.urlopen(request,timeout=60) as response:response.read()
 print('DETAILED_REPORT_AND_CASEBOOK_PUBLISHED',flush=True)
if __name__=='__main__':main()
