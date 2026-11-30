"""Verify frozen prediction provenance without reading reference answers."""
import hashlib,json,os,pathlib
import boto3
from retrieval import SYSTEM_PROMPT,validate_answer
def sha(b):return hashlib.sha256(b).hexdigest()
def main():
 root=pathlib.Path('/tmp/rag-eval')
 protocol_bytes=(root/'protocol.json').read_bytes();protocol=json.loads(protocol_bytes)
 questions_bytes=(root/'questions.json').read_bytes();questions={r['id']:r['question'] for r in json.loads(questions_bytes)}
 assert sha(questions_bytes)==protocol['questions_sha256']
 s=boto3.client('s3',endpoint_url=os.environ['S3_ENDPOINT'],region_name='us-east-1');prefix=protocol['storage_prefix']
 seal=json.loads(s.get_object(Bucket='rag-artifacts',Key=prefix+'/prediction-seal.json')['Body'].read())
 assert seal['protocol_sha256']==sha(protocol_bytes)
 for manifest_name in ['generation-code-manifest.json','scoring-code-manifest.json']:
  manifest=json.loads(s.get_object(Bucket='rag-artifacts',Key=prefix+'/'+manifest_name)['Body'].read())
  if 'files' in manifest:
   for filename,expected_hash in manifest['files'].items():
    assert sha((root/'repo/src'/filename).read_bytes())==expected_hash
  else:assert sha((root/'repo/src/heldout_score.py').read_bytes())==manifest['scorer_sha256']
 configurations={c['name']:c for c in protocol['configurations']}
 expected={(name,id) for name in configurations for id in questions};seen=set()
 evidence_keys=['chunk_id','document_id','document_version','pages','context_pages','scope_status','required_context_chunk_ids','native_recovery_candidates','text']
 audited_requests=0;audited_answers=0
 for entry in seal['predictions']:
  raw=s.get_object(Bucket='rag-artifacts',Key=entry['key'])['Body'].read()
  assert sha(raw)==entry['sha256']
  row=json.loads(raw);pair=(row['configuration']['name'],row['case_id'])
  assert pair in expected and pair not in seen;seen.add(pair)
  assert row['question']==questions[row['case_id']]
  assert row['configuration']==configurations[pair[0]]
  assert len(row.get('attempts',[]))<=protocol['generation_settings']['maximum_attempts']
  if row.get('request_sha256'):
   evidence=[]
   for item in row['evidence']:
    assert set(item)==set(evidence_keys)
    evidence.append({key:item[key] for key in evidence_keys})
   settings=protocol['generation_settings']
   body={"model":protocol['generation_models']['chat'],"messages":[{"role":"system","content":SYSTEM_PROMPT},
          {"role":"user","content":json.dumps({"question":row['question'],"evidence":evidence},ensure_ascii=False)}],
          "temperature":settings['temperature'],"max_tokens":settings['max_tokens'],
          "chat_template_kwargs":settings['chat_template_kwargs'],"response_format":settings['response_format']}
   assert sha(json.dumps(body).encode())==row['request_sha256'],'Request reconstruction mismatch'
   audited_requests+=1
  else:assert row['outcome'] in ('context_error','no_evidence') and not row['attempts']
  if row['outcome']=='valid':
   assert validate_answer(json.loads(row['raw_response']),row['evidence'])==row['answer']
   audited_answers+=1
 assert seen==expected
 result={'predictions':len(seen),'expected':len(expected),'request_hashes_verified':audited_requests,
         'raw_response_answer_consistency_verified':audited_answers,'reference_file_opened':False,
         'all_passed':True,'protocol_sha256':sha(protocol_bytes)}
 (root/'prediction-audit.json').write_text(json.dumps(result,indent=2))
 s.put_object(Bucket='rag-artifacts',Key=prefix+'/prediction-audit.json',Body=json.dumps(result,indent=2).encode(),ContentType='application/json',IfNoneMatch='*')
 print('PREDICTION_AUDIT='+json.dumps(result),flush=True)
if __name__=='__main__':main()
