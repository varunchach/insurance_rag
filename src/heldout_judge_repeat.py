"""Repeat a preregistered judge sample; never replace primary scores."""
import concurrent.futures,json,os,pathlib,sys,time
import boto3
from heldout_score import verify_seal,judge_case
from retrieval import MaaS
def strict(j):
 return bool(j['decision_correct'] and all(x['present_and_correct'] for x in j['required_points']) and not any(x['violated'] for x in j['forbidden_points']+j['must_not_use']))
def main():
 root=pathlib.Path('/tmp/rag-eval')
 protocol=json.loads((root/'protocol.json').read_text())
 plan=json.loads((root/'judge-repeat-plan.json').read_text())
 s=boto3.client('s3',endpoint_url=os.environ['S3_ENDPOINT'],region_name='us-east-1')
 s.head_object(Bucket='rag-artifacts',Key=protocol['storage_prefix']+'/prediction-seal.json')
 raw=(root/'sealed/dataset.json').read_bytes()
 _,preds=verify_seal(s,'rag-artifacts',protocol['storage_prefix'],protocol,raw)
 refs={x['id']:x for x in json.loads(raw)['items']}
 primary={(x['case_id'],x['configuration']):x for x in json.loads((root/'scores/scores.json').read_text())}
 client=MaaS(os.environ['MAAS_BASE_URL'],os.environ['MAAS_API_KEY'],'nomic-embed-text-v1-5','qwen38-27b')
 def one(p):
  row={'case_id':p['case_id'],'configuration':p['configuration']['name']}
  original=primary[(row['case_id'],row['configuration'])]
  if p['outcome']!='valid' or original['judge_status']!='ok':
   row['status']='not_eligible';return row
  try:
   j,usage=judge_case(client,p,refs[p['case_id']])
   row.update(status='ok',repeat_judge=j,usage=usage,decision_agreement=j['decision_correct']==original['judge']['decision_correct'],strict_pass_agreement=strict(j)==strict(original['judge']))
  except Exception as e:row.update(status='error',error_type=type(e).__name__)
  return row
 selected=[p for p in preds if p['case_id'] in plan['case_ids'] and p['configuration']['name'] in plan['configurations']]
 assert len(selected)==len(plan['case_ids'])*len(plan['configurations'])
 with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:rows=list(pool.map(one,selected))
 ok=[r for r in rows if r['status']=='ok']
 result={'plan':plan,'rows':rows,'summary':{'selected':len(rows),'compared':len(ok),'errors':sum(r['status']=='error' for r in rows),'ineligible':sum(r['status']=='not_eligible' for r in rows),'decision_agreement':sum(r['decision_agreement'] for r in ok)/len(ok) if ok else None,'strict_pass_agreement':sum(r['strict_pass_agreement'] for r in ok)/len(ok) if ok else None},'original_scores_replaced':False}
 blob=json.dumps(result,ensure_ascii=False,indent=2).encode()
 (root/'judge-repeat-results.json').write_bytes(blob)
 s.put_object(Bucket='rag-artifacts',Key=protocol['storage_prefix']+'/judge-repeat-results.json',Body=blob,ContentType='application/json',IfNoneMatch='*')
 print(json.dumps(result['summary']))
if __name__=='__main__':main()
