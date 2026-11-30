"use strict";
const $ = id => document.getElementById(id);
let token = "", last = null;
function status(message, error = false) { $("status").textContent = message; $("status").className = error ? "error" : ""; }
async function api(path, data) {
 const response = await fetch(path, {method:data ? "POST" : "GET", headers:{"Authorization":"Bearer "+token,...(data ? {"Content-Type":"application/json"} : {})},body:data ? JSON.stringify(data) : undefined,credentials:"same-origin"});
 const result = await response.json();
 if (!response.ok) { const error = new Error(result.error || "Request failed"); error.payload = result; throw error; }
 return result;
}
function renderTrace(events) {
 $("trace").replaceChildren(); $("graph").hidden = !events.length;
 for (const event of events) {
  const item = document.createElement("li");
  item.textContent = event.node + " · " + event.status + " · " + event.seconds.toFixed(3) + "s" +
   (event.round ? " · round " + event.round : "") +
   (event.evidence_chunks !== undefined ? " · " + event.evidence_chunks + " chunks" : "");
  $("trace").append(item);
 }
}
$("connect").addEventListener("click", async () => {
 token = $("access").value.trim(); $("access").value = "";
 try { const info = await api("api/info"); $("document").textContent = info.document_id+" · "+info.chunks+" chunks · "+info.dimensions+" dimensions · "+info.embedding_model+" / "+info.chat_model; $("connection").textContent = "Connected. Indexed document version: "+info.document_version; $("ask").disabled = false; status(""); }
 catch(error) { token = ""; $("ask").disabled = true; $("connection").textContent = error.message; }
});
$("disconnect").addEventListener("click", () => { token=""; last=null; $("access").value=""; $("ask").disabled=true; $("result").hidden=true; renderTrace([]); $("connection").textContent="Disconnected; access token cleared."; $("document").textContent="Connect to load the indexed document."; });
$("agent").addEventListener("change", () => { if ($("agent").checked) $("mode").value="hybrid"; $("mode").disabled=$("agent").checked; });
$("query").addEventListener("submit", async event => {
 event.preventDefault(); $("ask").disabled=true; $("result").hidden=true; last=null; renderTrace([]); status("Retrieving evidence and generating an answer…");
 try {
  last = await api("api/query",{question:$("question").value,mode:$("mode").value,k:Number($("topk").value),agent:$("agent").checked});
  renderTrace(last.trace || []); $("answer").textContent=last.answer.answer; $("outcome").textContent=last.answer.status; $("notice").textContent=last.notice || "";
  $("uncertainties").replaceChildren();
  if (last.answer.uncertainties?.length) { const heading=document.createElement("strong"); heading.textContent="Uncertainties"; const list=document.createElement("ul"); for(const text of last.answer.uncertainties) {const item=document.createElement("li");item.textContent=text;list.append(item);} $("uncertainties").append(heading,list); }
  $("evidence").replaceChildren(); const cited=new Set(last.answer.citations || []);
  for(const item of last.evidence) {
   const detail=document.createElement("details");detail.className="panel"+(cited.has(item.chunk_id)?" cited":"");
   const summary=document.createElement("summary");summary.textContent=(cited.has(item.chunk_id)?"CITED · ":"")+"Pages "+item.pages.join(", ")+" · "+item.chunk_id.slice(0,16)+"…";
   const meta=document.createElement("p");meta.className="muted"; const rank=last.ranking.find(r=>r.chunk_id===item.chunk_id); meta.textContent="Scope: "+item.scope_status+" · Full ID: "+item.chunk_id+(rank ? " · Cosine: "+rank.vector_score.toFixed(4)+" · BM25: "+rank.bm25_score.toFixed(4):"");
   const text=document.createElement("pre");text.textContent=item.text;detail.append(summary,meta,text);$("evidence").append(detail);
  }
  if(!last.evidence.length) {const p=document.createElement("p");p.textContent=last.mode==="agent"?"No eligible evidence was returned by the graph.":"No evidence returned."; $("evidence").append(p);}
  $("timing").textContent=last.seconds.toFixed(2)+" seconds · "+last.evidence.length+" displayed chunks"; $("raw").textContent=JSON.stringify(last,null,2);$("result").hidden=false;status("Completed. Verify the cited evidence before relying on the answer.");
 } catch(error) {renderTrace(error.payload?.trace || []); status(error.message,true);} finally {$("ask").disabled=!token;}
});
$("export").addEventListener("click",()=>{if(!last)return;const url=URL.createObjectURL(new Blob([JSON.stringify(last,null,2)],{type:"application/json"}));const a=document.createElement("a");a.href=url;a.download="rag-test-result.json";a.click();URL.revokeObjectURL(url);});
